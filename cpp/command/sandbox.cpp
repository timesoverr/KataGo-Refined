#include "../main.h"

#include <iostream>
#include <memory>

using namespace std;

#ifdef USE_TENSORRT_BACKEND

#include <NvInfer.h>
#include <NvOnnxParser.h>
#include "onnx.pb.h"

namespace {
  // Minimal TensorRT logger for the smoke test.
  struct SmokeTRTLogger : public nvinfer1::ILogger {
    void log(Severity severity, const char* msg) noexcept override {
      if(severity <= Severity::kWARNING)
        cout << "[TRT] " << msg << endl;
    }
  };
}

// Smoke test for the ONNX emit -> serialize -> nvonnxparser -> buildSerializedNetwork chain.
// Goal: prove that an onnx::ModelProto built with our (protobuf 3.12.4) library is accepted by
// TensorRT's bundled nvonnxparser and can be built into an engine, before we invest in a real
// ModelDesc -> ONNX emitter. The graph here is intentionally trivial: a single Identity node
// mapping one dynamic-batch input to one output.
int MainCmds::sandbox() {
  GOOGLE_PROTOBUF_VERIFY_VERSION;

  const int spatialC = 4;
  const int posLen = 19;

  // ---- Build the ONNX ModelProto ----
  onnx::ModelProto model;
  model.set_ir_version(onnx::IR_VERSION_2023_5_5);  // IR v9, accepted by TensorRT 10.x
  model.set_producer_name("katago-sandbox");
  {
    onnx::OperatorSetIdProto* opset = model.add_opset_import();
    opset->set_domain("");      // default ONNX domain
    opset->set_version(20);
  }
  {
    onnx::StringStringEntryProto* meta = model.add_metadata_props();
    meta->set_key("smoke_test");
    meta->set_value("identity");
  }

  onnx::GraphProto* graph = model.mutable_graph();
  graph->set_name("smoke_identity");

  // Input value_info: [batch(dynamic), spatialC, posLen, posLen], float32.
  auto addTensorValueInfo = [&](onnx::ValueInfoProto* vi, const string& name) {
    vi->set_name(name);
    onnx::TypeProto* type = vi->mutable_type();
    onnx::TypeProto::Tensor* tensorType = type->mutable_tensor_type();
    tensorType->set_elem_type(onnx::TensorProto::FLOAT);
    onnx::TensorShapeProto* shape = tensorType->mutable_shape();
    shape->add_dim()->set_dim_param("batch");  // dynamic batch dimension
    shape->add_dim()->set_dim_value(spatialC);
    shape->add_dim()->set_dim_value(posLen);
    shape->add_dim()->set_dim_value(posLen);
  };
  addTensorValueInfo(graph->add_input(), "input_spatial");
  addTensorValueInfo(graph->add_output(), "output_spatial");

  // Single Identity node: output_spatial = Identity(input_spatial)
  {
    onnx::NodeProto* node = graph->add_node();
    node->set_op_type("Identity");
    node->set_name("identity0");
    node->add_input("input_spatial");
    node->add_output("output_spatial");
  }

  string serialized;
  StringError::raiseIf(!model.SerializeToString(&serialized), "sandbox: failed to serialize ONNX ModelProto");
  cout << "Serialized ONNX ModelProto: " << serialized.size() << " bytes" << endl;

  // ---- Parse with TensorRT's nvonnxparser and build an engine ----
  SmokeTRTLogger trtLogger;
  auto builder = unique_ptr<nvinfer1::IBuilder>(nvinfer1::createInferBuilder(trtLogger));
  StringError::raiseIf(!builder, "sandbox: failed to create TensorRT builder");

  const auto explicitBatch = 1U << static_cast<uint32_t>(nvinfer1::NetworkDefinitionCreationFlag::kEXPLICIT_BATCH);
  auto network = unique_ptr<nvinfer1::INetworkDefinition>(builder->createNetworkV2(explicitBatch));
  StringError::raiseIf(!network, "sandbox: failed to create TensorRT network");

  auto parser = unique_ptr<nvonnxparser::IParser>(nvonnxparser::createParser(*network, trtLogger));
  StringError::raiseIf(!parser, "sandbox: failed to create ONNX parser");

  if(!parser->parse(serialized.data(), serialized.size())) {
    cout << "ONNX parse FAILED with " << parser->getNbErrors() << " error(s):" << endl;
    for(int i = 0; i < parser->getNbErrors(); i++)
      cout << "  " << parser->getError(i)->desc() << endl;
    throw StringError("sandbox: nvonnxparser failed to parse our ModelProto");
  }
  cout << "ONNX parse OK: network has " << network->getNbInputs() << " input(s), "
       << network->getNbOutputs() << " output(s), " << network->getNbLayers() << " layer(s)" << endl;

  auto config = unique_ptr<nvinfer1::IBuilderConfig>(builder->createBuilderConfig());
  // Dynamic batch needs an optimization profile.
  nvinfer1::IOptimizationProfile* profile = builder->createOptimizationProfile();
  profile->setDimensions("input_spatial", nvinfer1::OptProfileSelector::kMIN, nvinfer1::Dims4(1, spatialC, posLen, posLen));
  profile->setDimensions("input_spatial", nvinfer1::OptProfileSelector::kOPT, nvinfer1::Dims4(8, spatialC, posLen, posLen));
  profile->setDimensions("input_spatial", nvinfer1::OptProfileSelector::kMAX, nvinfer1::Dims4(8, spatialC, posLen, posLen));
  config->addOptimizationProfile(profile);

  auto plan = unique_ptr<nvinfer1::IHostMemory>(builder->buildSerializedNetwork(*network, *config));
  StringError::raiseIf(!plan, "sandbox: buildSerializedNetwork returned null");
  cout << "Built serialized engine: " << plan->size() << " bytes" << endl;

  cout << "Smoke test PASSED: emit -> serialize -> parse -> build chain works." << endl;

  google::protobuf::ShutdownProtobufLibrary();
  return 0;
}

#else  // USE_TENSORRT_BACKEND

int MainCmds::sandbox() {
  cout << "sandbox: ONNX smoke test requires the TensorRT backend (build with -DUSE_BACKEND=TENSORRT)." << endl;
  return 0;
}

#endif  // USE_TENSORRT_BACKEND
