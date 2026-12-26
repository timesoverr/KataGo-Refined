#ifndef NEURALNET_BACKENDBLOCKS_H_
#define NEURALNET_BACKENDBLOCKS_H_

#include "../neuralnet/desc.h"
#include <type_traits>

// The type-erased block stack is ordered as in the model. Keep the mapping
// from file tags to descriptor types and corresponding backend layers in one
// place. The backend still chooses its constructors and execution strategy.
template<class Plain, class Pooling, class Nested, class Attention, class FeedForward>
struct BackendBlocks {
  template<class D, class L>
  struct Types {
    using Descriptor = D;
    using Layer = L;
    static constexpr bool transformer = std::is_same_v<L,Attention> || std::is_same_v<L,FeedForward>;
  };

  template<class F>
  static void dispatch(int kind, F visit) {
    switch(kind) {
      case ORDINARY_BLOCK_KIND: return visit(Types<ResidualBlockDesc,Plain>{});
      case GLOBAL_POOLING_BLOCK_KIND: return visit(Types<GlobalPoolingResidualBlockDesc,Pooling>{});
      case NESTED_BOTTLENECK_BLOCK_KIND: return visit(Types<NestedBottleneckResidualBlockDesc,Nested>{});
      case TRANSFORMER_ATTENTION_BLOCK_KIND: return visit(Types<TransformerAttentionDesc,Attention>{});
      case TRANSFORMER_FFN_BLOCK_KIND: return visit(Types<TransformerFFNDesc,FeedForward>{});
      default: ASSERT_UNREACHABLE;
    }
  }

  template<class Stack, class Make>
  static void build(const std::vector<std::pair<int,unique_ptr_void>>& descriptions, Stack& blocks, Make make) {
    blocks.reserve(descriptions.size());
    for(const auto& entry: descriptions) {
      dispatch(entry.first,[&](auto types) {
        using Desc = typename decltype(types)::Descriptor;
        blocks.emplace_back(entry.first,make(types,static_cast<const Desc*>(entry.second.get())));
      });
    }
  }

  template<class F>
  static void visit(const std::pair<int,unique_ptr_void>& block, F fn) {
    dispatch(block.first,[&](auto types) {
      using Layer = typename decltype(types)::Layer;
      fn(static_cast<Layer*>(block.second.get()));
    });
  }
};

#endif
