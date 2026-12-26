#ifdef USE_OPENCL_BACKEND

#include "../neuralnet/openclhelpers.h"
#include "../neuralnet/openclhandles.h"
#include "../neuralnet/opencltuner.h"
#include "../neuralnet/openclkernels.h"
#include "../neuralnet/modelversion.h"
#include "../core/fileutils.h"
#include "../core/rand.h"
#include "../core/makedir.h"
#include "../core/threadsafecounter.h"
#include "../dataio/homedata.h"

#include <algorithm>
#include <cstring>
#include <initializer_list>
#include <set>
#include <type_traits>

using namespace std;
using namespace OpenCLHelpers;

using half_t = half_float::half;

static map<string,int> readDescKeyValues(const string& fileName, const string& desc) {
  istringstream kvIn(desc);
  string kvChunk;
  map<string,int> keyValues;
  while(getline(kvIn,kvChunk,' '))
  {
    if(kvChunk.length() <= 0) continue;
    size_t equalsPos = kvChunk.find_first_of('=');
    if(equalsPos == string::npos) continue;
    string leftChunk = Global::trim(kvChunk.substr(0,equalsPos));
    string rightChunk = Global::trim(kvChunk.substr(equalsPos+1));
    if(leftChunk.length() == 0)
      throw IOError("OpenCLTuner readDescKeyValues: key value pair without key in: " + desc + " in file " + fileName);
    if(rightChunk.length() == 0)
      throw IOError("OpenCLTuner readDescKeyValues: key value pair without value in: " + desc + " in file " + fileName);
    if(keyValues.find(leftChunk) != keyValues.end())
      throw IOError("OpenCLTuner readDescKeyValues: duplicate key: " + leftChunk);
    int value;
    if(!Global::tryStringToInt(rightChunk, value))
      throw IOError("OpenCLTuner readDescKeyValues: could not parse value for key " + leftChunk + " in file " + fileName);

    keyValues[leftChunk] = value;
  }
  return keyValues;
}

// Dimensions come from a tuning file as well as from the built-in sweep.
// Use wide intermediates. Even positive factors can yield a zero quotient.
static bool isMultipleOf(int x, int64_t divisor) {
  return divisor > 0 && x % divisor == 0;
}

static bool fitsWorkGroup(int x, int y, int z = 1) {
  return x > 0 && y > 0 && z > 0 && x <= 1024 / y / z;
}

static bool isPowerOfTwo(int x) {
  return x > 0 && (x & (x-1)) == 0;
}

namespace {
// File keys and compiler defines usually match. A null define marks a
// launch-time option. Preserve the historical text order for tuner files.
template<class Params>
struct TuneField {
  const char* name;
  int Params::*member;
  const char* define = name;
};

template<class P, size_t N>
static string formatFields(const P& p, const TuneField<P> (&fields)[N], bool compile = false) {
  string result;
  for(const auto& field: fields) {
    if(compile && !field.define)
      continue;
    if(!result.empty())
      result += ' ';
    if(compile)
      result += "-D";
    result += compile ? field.define : field.name;
    result += '=';
    result += Global::intToString(p.*field.member);
  }
  return result;
}

template<class P, size_t N>
static void readFields(P& p, const TuneField<P> (&fields)[N], const string& fileName, const string& desc) {
  const auto values = readDescKeyValues(fileName,desc);
  for(const auto& field: fields) {
    if(auto it = values.find(field.name); it != values.end())
      p.*field.member = it->second;
  }
}

using XGemmDirect = OpenCLParams::XGemmDirectParams;
constexpr TuneField<XGemmDirect> xGemmDirectFields[] = {
  {"WGD",&XGemmDirect::WGD}, {"MDIMCD",&XGemmDirect::MDIMCD}, {"NDIMCD",&XGemmDirect::NDIMCD},
  {"MDIMAD",&XGemmDirect::MDIMAD}, {"NDIMBD",&XGemmDirect::NDIMBD}, {"KWID",&XGemmDirect::KWID},
  {"VWMD",&XGemmDirect::VWMD}, {"VWND",&XGemmDirect::VWND}, {"PADA",&XGemmDirect::PADA},
  {"PADB",&XGemmDirect::PADB},
};

using XGemm = OpenCLParams::XGemmParams;
constexpr TuneField<XGemm> xGemmFields[] = {
  {"MWG",&XGemm::MWG}, {"NWG",&XGemm::NWG}, {"KWG",&XGemm::KWG}, {"MDIMC",&XGemm::MDIMC},
  {"NDIMC",&XGemm::NDIMC}, {"MDIMA",&XGemm::MDIMA}, {"NDIMB",&XGemm::NDIMB}, {"KWI",&XGemm::KWI},
  {"VWM",&XGemm::VWM}, {"VWN",&XGemm::VWN}, {"STRM",&XGemm::STRM}, {"STRN",&XGemm::STRN}, {"SA",&XGemm::SA},
  {"SB",&XGemm::SB},
};

using HGemmWmma = OpenCLParams::HGemmWmmaParams;
constexpr TuneField<HGemmWmma> hGemmWmmaFields[] = {
  {"MWG",&HGemmWmma::MWG}, {"NWG",&HGemmWmma::NWG}, {"KWG",&HGemmWmma::KWG}, {"MWAVE",&HGemmWmma::MWAVE},
  {"NWAVE",&HGemmWmma::NWAVE}, {"MWARP",&HGemmWmma::MWARP}, {"NWARP",&HGemmWmma::NWARP},
  {"VWM",&HGemmWmma::VWM}, {"VWN",&HGemmWmma::VWN}, {"SA",&HGemmWmma::SA}, {"SB",&HGemmWmma::SB},
};

using HGemmWmmaNCHW = OpenCLParams::HGemmWmmaNCHWParams;
constexpr TuneField<HGemmWmmaNCHW> hGemmWmmaNCHWFields[] = {
  {"MWG",&HGemmWmmaNCHW::MWG}, {"NWG",&HGemmWmmaNCHW::NWG}, {"KWG",&HGemmWmmaNCHW::KWG},
  {"MWAVE",&HGemmWmmaNCHW::MWAVE}, {"NWAVE",&HGemmWmmaNCHW::NWAVE}, {"MWARP",&HGemmWmmaNCHW::MWARP},
  {"NWARP",&HGemmWmmaNCHW::NWARP}, {"VWM",&HGemmWmmaNCHW::VWM}, {"VWN",&HGemmWmmaNCHW::VWN},
  {"SB",&HGemmWmmaNCHW::SB}, {"PAD_ELTS_PER_THREAD",&HGemmWmmaNCHW::PAD_ELTS_PER_THREAD,"ELTS_PER_THREAD"},
  {"PAD_ROWS_PER_THREAD",&HGemmWmmaNCHW::PAD_ROWS_PER_THREAD,"ROWS_PER_THREAD"},
};

template<class Conv>
constexpr TuneField<Conv> convFields[] = {
  {"INTILE_XSIZE",&Conv::INTILE_XSIZE}, {"INTILE_YSIZE",&Conv::INTILE_YSIZE},
  {"OUTTILE_XSIZE",&Conv::OUTTILE_XSIZE}, {"OUTTILE_YSIZE",&Conv::OUTTILE_YSIZE},
  {"transLocalSize0",&Conv::transLocalSize0,nullptr}, {"transLocalSize1",&Conv::transLocalSize1,nullptr},
  {"untransLocalSize0",&Conv::untransLocalSize0,nullptr},
  {"untransLocalSize1",&Conv::untransLocalSize1,nullptr},
  {"untransLocalSize2",&Conv::untransLocalSize2,nullptr},
};

using GPool = OpenCLParams::GPoolParams;
constexpr TuneField<GPool> gPoolFields[] = {
  {"XYSTRIDE",&GPool::XYSTRIDE}, {"CHANNELSTRIDE",&GPool::CHANNELSTRIDE}, {"BATCHSTRIDE",&GPool::BATCHSTRIDE},
};

using Transformer = OpenCLParams::TransformerParams;
constexpr TuneField<Transformer> transformerFields[] = {
  {"ATTN_BLOCK_Q",&Transformer::ATTN_BLOCK_Q}, {"ATTN_BLOCK_KV",&Transformer::ATTN_BLOCK_KV},
  {"Q_PER_THREAD",&Transformer::Q_PER_THREAD}, {"USE_TILED_ATTN",&Transformer::USE_TILED_ATTN,nullptr},
};

using TransformerRMSNorm = OpenCLParams::TransformerRMSNormParams;
constexpr TuneField<TransformerRMSNorm> transformerRMSNormFields[] = {
  {"WG_C_SIZE",&TransformerRMSNorm::WG_C_SIZE}, {"WG_XY_SIZE",&TransformerRMSNorm::WG_XY_SIZE},
  {"C_PER_THREAD",&TransformerRMSNorm::C_PER_THREAD},
};

using PointWise = OpenCLParams::PointWiseParams;
constexpr TuneField<PointWise> pointWiseFields[] = {
  {"ELTS_PER_THREAD",&PointWise::ELTS_PER_THREAD}, {"LOCAL_SIZE",&PointWise::LOCAL_SIZE,nullptr},
};

using AddChannelBiasesNCHW = OpenCLParams::AddChannelBiasesNCHWParams;
constexpr TuneField<AddChannelBiasesNCHW> addChannelBiasesNCHWFields[] = {
  {"XY_ELTS_PER_THREAD",&AddChannelBiasesNCHW::XY_ELTS_PER_THREAD},
  {"NC_ELTS_PER_THREAD",&AddChannelBiasesNCHW::NC_ELTS_PER_THREAD},
};

using SpatialRMSNorm = OpenCLParams::SpatialRMSNormParams;
constexpr TuneField<SpatialRMSNorm> spatialRMSNormFields[] = {
  {"TILE_SIZE",&SpatialRMSNorm::TILE_SIZE}, {"APPLY_ELTS_PER_THREAD",&SpatialRMSNorm::APPLY_ELTS_PER_THREAD},
};
}

string OpenCLParams::XGemmDirectParams::desc() const {
  return formatFields(*this,xGemmDirectFields);
}
string OpenCLParams::XGemmDirectParams::compileOptions() const {
  return formatFields(*this,xGemmDirectFields,true);
}
void OpenCLParams::XGemmDirectParams::fillFromDesc(const string& fileName, const string& desc) {
  readFields(*this,xGemmDirectFields,fileName,desc);
}
bool OpenCLParams::XGemmDirectParams::isValid() const {
  if(WGD <= 0 || MDIMCD <= 0 || NDIMCD <= 0 || MDIMAD <= 0 || NDIMBD <= 0 ||
     KWID <= 0 || VWMD <= 0 || VWND <= 0)
    return false;
  if(PADA < 0) return false;
  if(PADB < 0) return false;
  if(!isMultipleOf(WGD,KWID)) return false;
  if(!isMultipleOf(WGD,int64_t(MDIMCD)*VWMD)) return false;
  if(!isMultipleOf(WGD,int64_t(NDIMCD)*VWND)) return false;
  if(!isMultipleOf(WGD,int64_t(MDIMAD)*VWMD)) return false;
  if(!isMultipleOf(WGD,int64_t(NDIMBD)*VWND)) return false;
  if(!isMultipleOf(WGD,int64_t(MDIMCD)*NDIMCD/MDIMAD)) return false;
  return isMultipleOf(WGD,int64_t(MDIMCD)*NDIMCD/NDIMBD);
}

string OpenCLParams::XGemmParams::desc() const {
  return formatFields(*this,xGemmFields);
}
string OpenCLParams::XGemmParams::compileOptions() const {
  return formatFields(*this,xGemmFields,true);
}
void OpenCLParams::XGemmParams::fillFromDesc(const string& fileName, const string& desc) {
  readFields(*this,xGemmFields,fileName,desc);
}
bool OpenCLParams::XGemmParams::isValid() const {
  if(MWG <= 0 || NWG <= 0 || KWG <= 0 || MDIMC <= 0 || NDIMC <= 0 ||
     MDIMA <= 0 || NDIMB <= 0 || KWI <= 0 || VWM <= 0 || VWN <= 0)
    return false;
  if(STRM < 0 || STRM > 1) return false;
  if(STRN < 0 || STRN > 1) return false;
  if(SA < 0 || SA > 1) return false;
  if(SB < 0 || SB > 1) return false;
  if(!isMultipleOf(KWG,KWI)) return false;
  if(!isMultipleOf(MWG,int64_t(MDIMC)*VWM)) return false;
  if(!isMultipleOf(NWG,int64_t(NDIMC)*VWN)) return false;
  if(!isMultipleOf(MWG,int64_t(MDIMA)*VWM)) return false;
  if(!isMultipleOf(NWG,int64_t(NDIMB)*VWN)) return false;
  if(!isMultipleOf(KWG,VWM)) return false;
  if(!isMultipleOf(KWG,int64_t(MDIMC)*NDIMC/MDIMA)) return false;
  return isMultipleOf(KWG,int64_t(MDIMC)*NDIMC/NDIMB);
}
bool OpenCLParams::XGemmParams::isSimple() const {
  if(MDIMC != MDIMA) return false;
  if(NDIMC != NDIMB) return false;
  if(SA != SB) return false;
  if(VWM != VWN) return false;
  return MWG == NWG;
}

string OpenCLParams::HGemmWmmaParams::desc() const {
  return formatFields(*this,hGemmWmmaFields);
}
string OpenCLParams::HGemmWmmaParams::compileOptions() const {
  return formatFields(*this,hGemmWmmaFields,true);
}
void OpenCLParams::HGemmWmmaParams::fillFromDesc(const string& fileName, const string& desc) {
  readFields(*this,hGemmWmmaFields,fileName,desc);
}
template<class Params>
static bool validWmmaShape(const Params& p) {
  if(p.MWG <= 0 || p.NWG <= 0 || p.KWG <= 0 || p.MWAVE <= 0 || p.NWAVE <= 0)
    return false;
  if(p.SB < 0 || p.SB > 1 || (p.SB == 0 && p.VWN != 2))
    return false;
  if(!isMultipleOf(p.MWG,p.VWM) || !isMultipleOf(p.NWG,p.VWN) || !isMultipleOf(p.KWG,16))
    return false;
  if(!isMultipleOf(p.MWG,p.MWAVE) || !isMultipleOf(p.NWG,p.NWAVE))
    return false;
  if(!isMultipleOf(p.MWAVE,p.MWARP) || !isMultipleOf(p.NWAVE,p.NWARP))
    return false;
  if(!((p.MWARP == 8 && p.NWARP == 32) || (p.MWARP == 16 && p.NWARP == 16) || (p.MWARP == 32 && p.NWARP == 8)))
    return false;
  constexpr int warpSize = 32;
  return fitsWorkGroup(p.MWAVE/p.MWARP,p.NWAVE/p.NWARP,warpSize);
}

bool OpenCLParams::HGemmWmmaParams::isValid() const {
  return validWmmaShape(*this) && (SA == 1 || (SA == 0 && VWM == 2));
}
bool OpenCLParams::HGemmWmmaParams::isSimple() const {
  if(MWAVE != MWARP && MWAVE == MWG) return false;
  if(NWAVE != NWARP && NWAVE == NWG) return false;
  if(SA != SB) return false;
  if(VWM != VWN) return false;
  return MWG == NWG;
}

int OpenCLParams::HGemmWmmaNCHWParams::getRequiredCDivisor() const {
  // Optimized hgemmWmmaNCHW only supports channel counts that are multiples of 32.
  return 32;
}

string OpenCLParams::HGemmWmmaNCHWParams::desc() const {
  return formatFields(*this,hGemmWmmaNCHWFields);
}
string OpenCLParams::HGemmWmmaNCHWParams::compileOptions() const {
  return formatFields(*this,hGemmWmmaNCHWFields,true);
}
string OpenCLParams::HGemmWmmaNCHWParams::padDesc() const {
  string s;
  s += "PAD_ELTS_PER_THREAD=" + Global::intToString(PAD_ELTS_PER_THREAD);
  s += " PAD_ROWS_PER_THREAD=" + Global::intToString(PAD_ROWS_PER_THREAD);
  return s;
}
string OpenCLParams::HGemmWmmaNCHWParams::padCompileOptions() const {
  string s;
  s += "-DELTS_PER_THREAD=" + Global::intToString(PAD_ELTS_PER_THREAD);
  s += " -DROWS_PER_THREAD=" + Global::intToString(PAD_ROWS_PER_THREAD);
  return s;
}
void OpenCLParams::HGemmWmmaNCHWParams::fillFromDesc(const string& fileName, const string& desc) {
  readFields(*this,hGemmWmmaNCHWFields,fileName,desc);
}
bool OpenCLParams::HGemmWmmaNCHWParams::isValid() const {
  return validWmmaShape(*this) && MWARP <= MAX_MWARP && PAD_ELTS_PER_THREAD > 0 && PAD_ROWS_PER_THREAD > 0 &&
    isMultipleOf(getRequiredCDivisor(),NWG) && isMultipleOf(getRequiredCDivisor(),KWG);
}
bool OpenCLParams::HGemmWmmaNCHWParams::isSimple() const {
  if(MWAVE != MWARP && MWAVE == MWG) return false;
  if(NWAVE != NWARP && NWAVE == NWG) return false;
  return MWG == NWG;
}

string OpenCLParams::Conv3x3Params::desc() const {
  return formatFields(*this,convFields<OpenCLParams::Conv3x3Params>);
}
string OpenCLParams::Conv3x3Params::transDesc() const {
  string s;
  s += " transLocalSize0=" + Global::intToString(transLocalSize0);
  s += " transLocalSize1=" + Global::intToString(transLocalSize1);
  return s;
}
string OpenCLParams::Conv3x3Params::untransDesc() const {
  string s;
  s += " untransLocalSize0=" + Global::intToString(untransLocalSize0);
  s += " untransLocalSize1=" + Global::intToString(untransLocalSize1);
  s += " untransLocalSize2=" + Global::intToString(untransLocalSize2);
  return s;
}
string OpenCLParams::Conv3x3Params::compileOptions() const {
  return formatFields(*this,convFields<OpenCLParams::Conv3x3Params>,true) +
    " -DCONV_XSIZE=3 -DCONV_YSIZE=3 -DINTILE_XOFFSET=(-1) -DINTILE_YOFFSET=(-1)";
}
void OpenCLParams::Conv3x3Params::fillFromDesc(const string& fileName, const string& desc) {
  readFields(*this,convFields<OpenCLParams::Conv3x3Params>,fileName,desc);
}
bool OpenCLParams::Conv3x3Params::isValid() const {
  // Supported square Winograd tiles.
  return fitsWorkGroup(transLocalSize0,transLocalSize1) &&
    fitsWorkGroup(untransLocalSize0,untransLocalSize1,untransLocalSize2) &&
    (OUTTILE_XSIZE == 2 || OUTTILE_XSIZE == 4) && OUTTILE_YSIZE == OUTTILE_XSIZE &&
    INTILE_XSIZE == OUTTILE_XSIZE + 2 && INTILE_YSIZE == INTILE_XSIZE;
}


string OpenCLParams::Conv5x5Params::desc() const {
  return formatFields(*this,convFields<OpenCLParams::Conv5x5Params>);
}
string OpenCLParams::Conv5x5Params::transDesc() const {
  string s;
  s += " transLocalSize0=" + Global::intToString(transLocalSize0);
  s += " transLocalSize1=" + Global::intToString(transLocalSize1);
  return s;
}
string OpenCLParams::Conv5x5Params::untransDesc() const {
  string s;
  s += " untransLocalSize0=" + Global::intToString(untransLocalSize0);
  s += " untransLocalSize1=" + Global::intToString(untransLocalSize1);
  s += " untransLocalSize2=" + Global::intToString(untransLocalSize2);
  return s;
}
string OpenCLParams::Conv5x5Params::compileOptions() const {
  return formatFields(*this,convFields<OpenCLParams::Conv5x5Params>,true) +
    " -DCONV_XSIZE=5 -DCONV_YSIZE=5 -DINTILE_XOFFSET=(-2) -DINTILE_YOFFSET=(-2)";
}
void OpenCLParams::Conv5x5Params::fillFromDesc(const string& fileName, const string& desc) {
  readFields(*this,convFields<OpenCLParams::Conv5x5Params>,fileName,desc);
}
bool OpenCLParams::Conv5x5Params::isValid() const {
  // Supported square Winograd tiles.
  return fitsWorkGroup(transLocalSize0,transLocalSize1) &&
    fitsWorkGroup(untransLocalSize0,untransLocalSize1,untransLocalSize2) &&
    OUTTILE_XSIZE == 2 && OUTTILE_YSIZE == OUTTILE_XSIZE &&
    INTILE_XSIZE == OUTTILE_XSIZE + 4 && INTILE_YSIZE == INTILE_XSIZE;
}


string OpenCLParams::GPoolParams::desc() const {
  return formatFields(*this,gPoolFields);
}
string OpenCLParams::GPoolParams::compileOptions() const {
  return formatFields(*this,gPoolFields,true) +
    " -DLOCALSIZE_TOTAL=" + Global::int64ToString(int64_t(XYSTRIDE) * CHANNELSTRIDE * BATCHSTRIDE);
}
void OpenCLParams::GPoolParams::fillFromDesc(const string& fileName, const string& desc) {
  readFields(*this,gPoolFields,fileName,desc);
}
bool OpenCLParams::GPoolParams::isValid() const {
  return isPowerOfTwo(XYSTRIDE) && fitsWorkGroup(XYSTRIDE,CHANNELSTRIDE,BATCHSTRIDE);
}

string OpenCLParams::TransformerParams::desc() const {
  return formatFields(*this,transformerFields);
}
string OpenCLParams::TransformerParams::compileOptions() const {
  return formatFields(*this,transformerFields,true);
}
void OpenCLParams::TransformerParams::fillFromDesc(const string& fileName, const string& desc) {
  readFields(*this,transformerFields,fileName,desc);
}
bool OpenCLParams::TransformerParams::isValid() const {
  if(ATTN_BLOCK_Q <= 0) return false;
  if(ATTN_BLOCK_KV <= 0) return false;
  // Must be power of 2
  if((ATTN_BLOCK_Q & (ATTN_BLOCK_Q-1)) != 0) return false;
  if((ATTN_BLOCK_KV & (ATTN_BLOCK_KV-1)) != 0) return false;
  // Reasonable limits
  if(ATTN_BLOCK_Q > 256) return false;
  if(ATTN_BLOCK_KV > 128) return false;
  if(Q_PER_THREAD < 1 || Q_PER_THREAD > 8) return false;
  if((Q_PER_THREAD & (Q_PER_THREAD-1)) != 0) return false;
  return USE_TILED_ATTN == 0 || USE_TILED_ATTN == 1;
}

string OpenCLParams::TransformerRMSNormParams::desc() const {
  return formatFields(*this,transformerRMSNormFields);
}
string OpenCLParams::TransformerRMSNormParams::compileOptions() const {
  return formatFields(*this,transformerRMSNormFields,true);
}
void OpenCLParams::TransformerRMSNormParams::fillFromDesc(const string& fileName, const string& desc) {
  readFields(*this,transformerRMSNormFields,fileName,desc);
}
bool OpenCLParams::TransformerRMSNormParams::isValid() const {
  if(!isPowerOfTwo(WG_C_SIZE) || WG_C_SIZE > 1024) return false;
  if(!isPowerOfTwo(WG_XY_SIZE) || WG_XY_SIZE > 32) return false;
  if(WG_C_SIZE * WG_XY_SIZE > 1024) return false;
  return isPowerOfTwo(C_PER_THREAD) && C_PER_THREAD <= 32;
}

string OpenCLParams::PointWiseParams::desc() const {
  return formatFields(*this,pointWiseFields);
}
string OpenCLParams::PointWiseParams::compileOptions() const {
  return formatFields(*this,pointWiseFields,true);
}
void OpenCLParams::PointWiseParams::fillFromDesc(const string& fileName, const string& desc) {
  readFields(*this,pointWiseFields,fileName,desc);
}
bool OpenCLParams::PointWiseParams::isValid() const {
  if(!isPowerOfTwo(ELTS_PER_THREAD) || ELTS_PER_THREAD > 32) return false;
  if(LOCAL_SIZE < 32) return false;
  if(LOCAL_SIZE > 512) return false;
  return (LOCAL_SIZE & (LOCAL_SIZE-1)) == 0;
}

string OpenCLParams::AddChannelBiasesNCHWParams::desc() const {
  return formatFields(*this,addChannelBiasesNCHWFields);
}
string OpenCLParams::AddChannelBiasesNCHWParams::compileOptions() const {
  return formatFields(*this,addChannelBiasesNCHWFields,true);
}
void OpenCLParams::AddChannelBiasesNCHWParams::fillFromDesc(const string& fileName, const string& desc) {
  readFields(*this,addChannelBiasesNCHWFields,fileName,desc);
}
bool OpenCLParams::AddChannelBiasesNCHWParams::isValid() const {
  if(!isPowerOfTwo(XY_ELTS_PER_THREAD) || XY_ELTS_PER_THREAD > 4) return false;
  return isPowerOfTwo(NC_ELTS_PER_THREAD) && NC_ELTS_PER_THREAD <= 8;
}

string OpenCLParams::SpatialRMSNormParams::desc() const {
  return formatFields(*this,spatialRMSNormFields);
}
string OpenCLParams::SpatialRMSNormParams::reduceCompileOptions() const {
  string s;
  s += "-DTILE_SIZE=" + Global::intToString(TILE_SIZE);
  return s;
}
string OpenCLParams::SpatialRMSNormParams::applyCompileOptions() const {
  string s;
  s += "-DAPPLY_ELTS_PER_THREAD=" + Global::intToString(APPLY_ELTS_PER_THREAD);
  return s;
}
void OpenCLParams::SpatialRMSNormParams::fillFromDesc(const string& fileName, const string& desc) {
  readFields(*this,spatialRMSNormFields,fileName,desc);
}
bool OpenCLParams::SpatialRMSNormParams::isValid() const {
  if(!isPowerOfTwo(TILE_SIZE) || TILE_SIZE > 1024) return false;
  return isPowerOfTwo(APPLY_ELTS_PER_THREAD) && APPLY_ELTS_PER_THREAD <= 32;
}

// File order is part of the versioned format, independent of in-memory layout.
template<typename Config, typename F>
static void visitTuningFile(Config& config, F visit) {
  visit("canUseFP16Storage",config.canUseFP16Storage);
  visit("canUseFP16Compute",config.canUseFP16Compute);
  visit("canUseFP16TensorCores",config.canUseFP16TensorCores);
  visit("canUseFP16TensorCoresFor1x1",config.canUseFP16TensorCoresFor1x1);
  visit("shouldUseFP16Storage",config.shouldUseFP16Storage);
  visit("shouldUseFP16Compute",config.shouldUseFP16Compute);
  visit("shouldUseFP16TensorCores",config.shouldUseFP16TensorCores);
  visit("shouldUseFP16TensorCoresFor1x1",config.shouldUseFP16TensorCoresFor1x1);
  visit("xGemmDirect",config.xGemmDirect);
  visit("xGemm",config.xGemm);
  visit("xGemm16",config.xGemm16);
  visit("hGemmWmma",config.hGemmWmma);
  visit("hGemmWmmaNCHW",config.hGemmWmmaNCHW);
  visit("conv3x3",config.conv3x3);
  visit("conv5x5",config.conv5x5);
  visit("gPool",config.gPool);
  visit("transformer",config.transformer);
  visit("transformerRMSNorm",config.transformerRMSNorm);
  visit("pointWise",config.pointWise);
  visit("addChannelBiasesNCHW",config.addChannelBiasesNCHW);
  visit("spatialRMSNorm",config.spatialRMSNorm);
}

bool OpenCLTuneParams::isValid() const {
  bool valid = true;
  visitTuningFile(*this,[&](const char*, const auto& value) {
    if constexpr(!std::is_same_v<std::decay_t<decltype(value)>,bool>)
      valid = valid && value.isValid();
  });
  if(!valid)
    return false;

  // "should" implies "can"
  if(shouldUseFP16Storage && !canUseFP16Storage) return false;
  if(shouldUseFP16Compute && !canUseFP16Compute) return false;
  if(shouldUseFP16TensorCores && !canUseFP16TensorCores) return false;
  if(shouldUseFP16TensorCoresFor1x1 && !canUseFP16TensorCoresFor1x1) return false;
  // Tensor cores (batched or 1x1) require FP16 storage
  if(canUseFP16TensorCores && !canUseFP16Storage) return false;
  if(canUseFP16TensorCoresFor1x1 && !canUseFP16Storage) return false;

  return true;
}

// Configurations with identical values must compare equal even if constructed
// separately. Never silently start comparing uninitialized padding.
static_assert(std::has_unique_object_representations_v<OpenCLTuneParams>,
              "Compare individual tuning fields if this structure acquires padding");
static int compareConfigs(const OpenCLTuneParams& a, const OpenCLTuneParams& b) {
  return std::memcmp(&a,&b,sizeof(a));
}

bool OpenCLTuneParams::operator==(const OpenCLTuneParams& other) const {
  return this == &other || compareConfigs(*this,other) == 0;
}

int OpenCLTuneParams::getXGemmMPaddingMult(bool usingFP16Compute, bool usingFP16TensorCores) const {
  if(usingFP16TensorCores) {
    return hGemmWmma.MWG;
  }
  return usingFP16Compute ? xGemm16.MWG : xGemm.MWG;
}
int OpenCLTuneParams::getXGemmNPaddingMult(bool usingFP16Compute, bool usingFP16TensorCores) const {
  if(usingFP16TensorCores) {
    return hGemmWmma.NWG;
  }
  return usingFP16Compute ? xGemm16.NWG : xGemm.NWG;
}
int OpenCLTuneParams::getXGemmKPaddingMult(bool usingFP16Compute, bool usingFP16TensorCores) const {
  if(usingFP16TensorCores) {
    return hGemmWmma.KWG;
  }
  return usingFP16Compute ? xGemm16.KWG : xGemm.KWG;
}

int OpenCLTuneParams::getPaddedNNXYLen(int nnXLen, int nnYLen, bool usingFP16TensorCoresFor1x1) const {
  if(usingFP16TensorCoresFor1x1) {
    int spatialAlignment = std::max(16, (int)hGemmWmmaNCHW.MWARP);
    return roundUpToMultipleInt(nnXLen * nnYLen, spatialAlignment);
  }
  return nnXLen * nnYLen;
}


static const int TUNER_VERSION = 13;
static const char* TUNEPARAMS_VERSION_LINE = "VERSION=13";
void OpenCLTuneParams::save(const string& filename, const OpenCLTuneParams& config) {
  ofstream out;
  FileUtils::open(out,filename);
  out << TUNEPARAMS_VERSION_LINE << "\n";
  visitTuningFile(config,[&](const char* name, const auto& value) {
    out << "#" << name << "\n";
    if constexpr(std::is_same_v<std::decay_t<decltype(value)>,bool>)
      out << value << "\n";
    else
      out << value.desc() << "\n";
  });
  out.flush();
  out.close();
}


OpenCLTuneParams OpenCLTuneParams::load(const string& filename) {
  vector<string> lines = FileUtils::readFileLines(filename, '\n');
  vector<string> filteredLines;
  for(size_t i = 0; i<lines.size(); i++) {
    string line = Global::stripComments(lines[i]);
    line = Global::trim(line);
    if(line.length() > 0)
      filteredLines.push_back(line);
  }
  if(filteredLines.size() <= 0)
    throw IOError("OpenCLTuneParams::load: no params in file " + filename);
  if(filteredLines[0] != TUNEPARAMS_VERSION_LINE)
    throw IOError("OpenCLTuneParams::load: expected first line to be " + string(TUNEPARAMS_VERSION_LINE) + " in " + filename);

  if(filteredLines.size() != 22)
    throw IOError("OpenCLTuneParams::load: unexpected number of parameter lines in file " + filename);

  OpenCLTuneParams config;
  size_t next = 1;
  visitTuningFile(config,[&](const char*, auto& value) {
    const string& line = filteredLines.at(next++);
    if constexpr(std::is_same_v<std::decay_t<decltype(value)>,bool>)
      value = Global::stringToInt(line) != 0;
    else
      value.fillFromDesc(filename,line);
  });
  return config;
}

static cl_mem constantReadOnlyBufferFloat(cl_context context, int numElts, float constant) {
  vector<float> values(numElts,constant);
  return createReadOnlyBuffer(context,values);
}

static cl_mem unitMask(cl_context context, int count, bool fp16) {
  if(!fp16)
    return constantReadOnlyBufferFloat(context,count,1.0f);
  vector<half_t> mask(count,half_float::half_cast<half_t>(1.0f));
  return createReadOnlyBuffer(context,mask);
}

// Keep seed sequences identical for the CPU and device reference paths.
// Round half input directly from double, never through intermediate FP32.
template<class T = float>
static vector<T> unitSamples(const char* seed, int count) {
  vector<T> values(count);
  if(count > 0) {
    Rand rand(seed);
    for(T& value : values) {
      if constexpr(std::is_same_v<T,half_t>)
        value = half_float::half_cast<half_t>(rand.nextDouble(1.0));
      else
        value = (float)rand.nextDouble(1.0);
    }
  }
  return values;
}

static cl_mem unitInput(cl_context context, bool fp16, const char* seed, int count) {
  if(fp16) {
    auto values = unitSamples<half_t>(seed,count);
    return createReadOnlyBuffer(context,values);
  }
  auto values = unitSamples(seed,count);
  return createReadOnlyBuffer(context,values);
}

static cl_mem randomReadOnlyBufferFloat(const char* seed, cl_context context, int numElts, double scale, vector<float>& ret) {
  ret.resize(numElts);
  Rand rand(seed);
  for(float& v: ret)
    v = (float)rand.nextDouble(scale);
  return createReadOnlyBuffer(context,ret);
}
static cl_mem randomReadOnlyBufferHalf(const char* seed, cl_context context, int numElts, double scale, vector<float>& ret) {
  vector<half_t> buf(numElts);
  ret.resize(numElts);
  Rand rand(seed);
  for(int i = 0; i<numElts; i++) {
    double d = rand.nextDouble(scale);
    ret[i] = (float)d;
    buf[i] = half_float::half_cast<half_t>(d);
  }
  return createReadOnlyBuffer(context,buf);
}
static cl_mem randomReadOnly3dPaddedBufferFloat(
  const char* seed, cl_context context,
  int batchSize, int ySize, int ySizePadded, int xSize, int xSizePadded,
  double scale, vector<float>& ret
) {
  ret.assign((size_t)batchSize*ySizePadded*xSizePadded,0.0f);
  Rand rand(seed);
  for(int n = 0; n<batchSize; n++) {
    for(int y = 0; y<ySize; y++) {
      const size_t row = ((size_t)n * ySizePadded + y) * xSizePadded;
      for(int x = 0; x<xSize; x++)
        ret[row+x] = (float)rand.nextDouble(scale);
    }
  }
  return createReadOnlyBuffer(context,ret);
}
static cl_mem randomReadOnly3dPaddedBufferHalf(
  const char* seed, cl_context context,
  int batchSize, int ySize, int ySizePadded, int xSize, int xSizePadded,
  double scale, vector<float>& ret
) {
  vector<half_t> buf((size_t)batchSize*ySizePadded*xSizePadded);
  ret.resize((size_t)batchSize*ySizePadded*xSizePadded);
  Rand rand(seed);
  size_t i = 0;
  for(int n = 0; n<batchSize; n++) {
    for(int y = 0; y<ySizePadded; y++) {
      for(int x = 0; x<xSizePadded; x++) {
        double d;
        d = y < ySize && x < xSize ? rand.nextDouble(scale) : 0.0;

        ret[i] = (float)d;
        buf[i] = half_float::half_cast<half_t>(d);
        i += 1;
      }
    }
  }
  return createReadOnlyBuffer(context,buf);
}



// Each tuning axis lists the normal values, optionally followed by the
// exhaustive sweep's values. Iterate the final axis outermost, as in the
// original Cartesian product. Only materialize valid, complete candidates.
template<class P>
struct TuneAxis {
  int P::*field;
  vector<int> normal;
  vector<int> exhaustive = {};
};

template<class P>
static vector<OpenCLTuneParams> candidates(
  OpenCLTuneParams cfg, P OpenCLTuneParams::*group, bool full,
  std::initializer_list<TuneAxis<P>> axes, bool (P::*simple)() const = nullptr
) {
  vector<OpenCLTuneParams> valid;
  auto& p = cfg.*group;
  auto expand = [&](auto& self, size_t n) -> void {
    if(n == 0) {
      if(p.isValid() && (full || !simple || (p.*simple)()))
        valid.push_back(cfg);
      return;
    }
    const auto& axis = axes.begin()[n-1];
    const auto& values = full && !axis.exhaustive.empty() ? axis.exhaustive : axis.normal;
    for(int value: values) {
      p.*axis.field = value;
      self(self,n-1);
    }
  };
  expand(expand,axes.size());
  return valid;
}

static void shuffleConfigs(
  vector<OpenCLTuneParams>& configs
) {
  Rand rand;
  if(configs.size() == 0)
    return;
  for(size_t i = configs.size()-1; i > 0; i--) {
    size_t j = (size_t)rand.nextUInt64(i+1);
    std::swap(configs[i],configs[j]);
  }
}

static void dedupConfigsStable(vector<OpenCLTuneParams>& configs) {
  // As in operator==, compare the parameter bytes. The set only indexes
  // the original storage. Keep the first occurrence, including the reference.
  auto less = [](const OpenCLTuneParams* a, const OpenCLTuneParams* b) {
    return compareConfigs(*a,*b) < 0;
  };
  set<const OpenCLTuneParams*,decltype(less)> seen(less);
  vector<OpenCLTuneParams> unique;
  unique.reserve(configs.size());
  for(const auto& cfg: configs) {
    if(seen.insert(&cfg).second)
      unique.push_back(cfg);
  }
  configs.swap(unique);
}

struct OpenCLTuneAccums {
  bool bad = false;
  cl_int badErr = 0;
  string detailedErrorMessage;
  double weightCounted = 0;
  double weightedTimeTaken = 0;

  void countResultAndFreeEvent(cl_int err, cl_event event, double weight) {
    if(err != 0) {
      if(!bad) {
        bad = true;
        badErr = err;
      }
      return;
    }

    OwnedEvent completed(event);
    err = clWaitForEvents(1, &event);
    //If the kernel does bad things the error might also pop up here
    if(err != 0) {
      if(!bad) {
        bad = true;
        badErr = err;
      }
      return;
    }

    cl_ulong time_start, time_end;
    err = clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_START, sizeof(time_start), &time_start, NULL); CHECK_ERR(err);
    err = clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_END, sizeof(time_end), &time_end, NULL); CHECK_ERR(err);

    weightedTimeTaken += (time_end - time_start) * 1e-9 * weight;
    weightCounted += weight;
  }

};

namespace {
// All tuning phases use the same device, board, model and diagnostics.
// Keep their lifetime scoped to a single OpenCLTuner::tune invocation.
struct TuneSession {
  const OpenCLTuneParams& untunedConfig;
  const cl_context& context;
  cl_command_queue& commandQueue;
  const vector<cl_device_id>& deviceIdsToUse;
  int batchSize;
  int nnXLen;
  int nnYLen;
  const OpenCLTuner::ModelInfoForTuning& modelInfo;
  bool full;
  ostream& out;
  bool verboseErrors;
  bool verboseTuner;

  bool testAllConfigs(
    bool stopOnReferenceImplFail,
    vector<OpenCLTuneParams> configs,
    OpenCLTuneParams& currentConfig,
    OpenCLTuneParams referenceConfig,
    double errorToleranceScale,
    const std::function<string(const OpenCLTuneParams&)>& getDesc,
    const std::function<OpenCLTuneAccums(const OpenCLTuneParams& cfg, vector<float>& ret, bool)>& testConfig,
    double& bestKernelsPerSecondBuf
  ) const;

  OwnedKernel compile(
    OpenCLTuneAccums& accums, const string& programName, const char* kernelName,
    const string& source, const string& options
  ) const {
    cl_program raw = nullptr;
    if(!tryCompileProgram(programName,context,deviceIdsToUse,source,options,raw,accums.detailedErrorMessage)) {
      accums.bad = true;
      accums.badErr = CL_BUILD_PROGRAM_FAILURE;
      return {};
    }
    // A successfully created kernel retains its program. On a failure the
    // local program reference is still released on the way out.
    OwnedProgram program(raw);
    cl_int err;
    OwnedKernel kernel(clCreateKernel(program,kernelName,&err));
    if(err != CL_SUCCESS) {
      accums.bad = true;
      accums.badErr = err;
      return {};
    }
    return kernel;
  }

  void tuneXGemmDirect(OpenCLTuneParams currentConfig, OpenCLTuneParams& tunedConfig, double& bestKernelsPerSecond) const;
  template<class P>
  OpenCLTuneAccums testBatchedGemm(
    const OpenCLTuneParams& cfg, P OpenCLTuneParams::*group, bool useFP16Storage, bool useFP16Compute,
    vector<float>& ret, bool computeOnCPU
  ) const;
  bool tuneConvolutionGemm(
    OpenCLTuneParams currentConfig, bool useFP16Storage, bool useFP16Compute,
    OpenCLTuneParams& tunedConfig, double& bestKernelsPerSecond
  ) const;
  bool tuneXGemm(OpenCLTuneParams currentConfig, bool useFP16Storage, OpenCLTuneParams& tunedConfig, double& bestKernelsPerSecond) const;
  bool tuneXGemm16(OpenCLTuneParams currentConfig, OpenCLTuneParams& tunedConfig, double& bestKernelsPerSecond) const;
  bool tuneHGemmWmma(OpenCLTuneParams currentConfig, OpenCLTuneParams& tunedConfig, double& bestKernelsPerSecond) const;
  bool tuneHGemmWmmaNCHW(OpenCLTuneParams currentConfig, OpenCLTuneParams& tunedConfig, double& bestKernelsPerSecond) const;
  void tuneWinograd(OpenCLTuneParams& current, const string& fpOptions, bool inverse) const;

  template<class Describe, class Test>
  void tuneRequired(
    const string& phase, OpenCLTuneParams& current, const OpenCLTuneParams& reference,
    vector<OpenCLTuneParams> configs, double tolerance, Describe describe, Test test
  ) const {
    double bestRate = 0.0;
    if(!testAllConfigs(false,std::move(configs),current,reference,tolerance,describe,test,bestRate))
      throw StringError("Tuning " + phase + " failed - could not find any working configuration");
  }

  void tuneTransform(OpenCLTuneParams& currentConfig, const string& maybeFP16CompileOptions) const;
  void tuneUntransform(OpenCLTuneParams& currentConfig, const string& maybeFP16CompileOptions) const;
  void tuneGPool(OpenCLTuneParams& currentConfig, const string& maybeFP16CompileOptions) const;
  void tuneTransformerAttention(OpenCLTuneParams& currentConfig, const string& maybeFP16CompileOptions) const;
  void tunePointWise(OpenCLTuneParams& currentConfig, const string& maybeFP16CompileOptions) const;
  void tuneAddChannelBiasesNCHW(OpenCLTuneParams& currentConfig, const string& maybeFP16CompileOptions) const;
  void tuneTransformerRMSNorm(OpenCLTuneParams& currentConfig, const string& maybeFP16CompileOptions) const;
  void tuneSpatialRMSNorm(OpenCLTuneParams& currentConfig, const string& maybeFP16CompileOptions) const;
};
}

bool TuneSession::testAllConfigs(
  bool stopOnReferenceImplFail,
  vector<OpenCLTuneParams> configs,
  OpenCLTuneParams& currentConfig,
  OpenCLTuneParams referenceConfig,
  double errorToleranceScale,
  const std::function<string(const OpenCLTuneParams&)>& getDesc,
  const std::function<OpenCLTuneAccums(const OpenCLTuneParams& cfg, vector<float>& ret, bool)>& testConfig,
  double& bestKernelsPerSecondBuf
) const {
  //Insert the reference configuration first
  configs.insert(configs.begin(),referenceConfig);
  dedupConfigsStable(configs);

  double bestScore = 0.0;
  double bestKernelsPerSecond = 0.0;
  int lastBestIdx = 0;
  bool anythingGoodYet = false;
  int numTested = 0;
  int numTestedRunnable = 0;

  bool referenceRetIsFilled = false;
  vector<float> referenceRet;
  vector<float> ret;

  // First get a result computed on CPU to compare to.
  {
    OpenCLTuneAccums cpuAccums = testConfig(referenceConfig,referenceRet,/*computeOnCPU=*/true);
    if(!cpuAccums.bad)
      referenceRetIsFilled = true;
  }

  out << "Testing " << configs.size() << " different configs" << endl;
  for(int i = 0; i<configs.size(); i++) {
    OpenCLTuneAccums accums = testConfig(configs[i],ret,false);

    numTested++;
    if(accums.bad) {
      if(verboseErrors) {
        out << "Tuning " << i << "/" << configs.size() << " failed: " << getErrorMessage(accums.badErr) << endl;
        if(accums.detailedErrorMessage.size() > 0)
          out << accums.detailedErrorMessage << endl;
      }
      if(i == 0) {
        if(stopOnReferenceImplFail)
          return false;
        out << "WARNING: Reference implementation failed: " << getErrorMessage(accums.badErr) << endl;
      }
    }
    else {
      if(!referenceRetIsFilled) {
        // There was no CPU result, so just use the first GPU result to compare error against.
        //Unless something has gone really weird, this should be the reference GPU implementation
        referenceRet = ret;
        referenceRetIsFilled = true;
      }

      numTestedRunnable++;

      double squerr = 0.0;
      double sqmag = 0.0;
      if(referenceRet.size() != ret.size())
        squerr = std::numeric_limits<double>::infinity();
      else {
        for(int j = 0; j<referenceRet.size(); j++) {
          if(!isfinite(referenceRet[j]) || !isfinite(ret[j]))
            squerr = std::numeric_limits<double>::infinity();
          else {
            double diff = (double)referenceRet[j] - (double)ret[j];
            squerr += diff * diff;
            sqmag += (double)referenceRet[j] * (double)referenceRet[j];
          }
        }
      }

      double kernelsPerSecond = accums.weightCounted / accums.weightedTimeTaken;
      double errorProp = sqrt(squerr / (sqmag + 1e-30));
      double errorPropBreakThreshold = std::min(0.5, errorToleranceScale * 5.0);
      if(!isfinite(errorProp) || errorProp > errorPropBreakThreshold)
        errorProp = 1.0;
      double errorPenaltyFactor = 1.0 - sqrt(errorProp / (errorProp + errorToleranceScale));
      if(errorProp > 1e-5)
        errorPenaltyFactor *= 0.90;
      if(errorProp > errorPropBreakThreshold)
        errorPenaltyFactor = 0.0;

      double score = kernelsPerSecond * errorPenaltyFactor;
      if(verboseTuner || score > bestScore || !anythingGoodYet) {
        out << "Tuning "
            << (!verboseTuner ? "" : score > bestScore ? "* " : "  ")
            << i << "/"  << configs.size()
            << (i == 0 ? " (reference)" : "")
            << " Calls/sec " << kernelsPerSecond
            << " ErrorProp " << errorProp
            << " " << getDesc(configs[i]) << endl;
      }
      if(score > bestScore) {
        anythingGoodYet = true;
        bestKernelsPerSecond = kernelsPerSecond;
        bestScore = score;
        currentConfig = configs[i];
        lastBestIdx = i;
      }
    }
    if(i % 20 == 0 && i >= lastBestIdx+10)
      out << "Tuning " << i << "/" << configs.size() << " ..." << endl;
  }
  if(!anythingGoodYet) {
    out << "ERROR: Could not find any configuration that worked" << endl;
    return false;
  }

  bestKernelsPerSecondBuf = bestKernelsPerSecond;
  return true;
}

static void findTransformerInfo(
  const std::vector<std::pair<int, unique_ptr_void>>& blocks,
  int& headDim, int& vHeadDim, int& numHeads, int& numKVHeads, int& ffnChannels
) {
  for(size_t i = 0; i < blocks.size(); i++) {
    if(blocks[i].first == TRANSFORMER_ATTENTION_BLOCK_KIND) {
      const TransformerAttentionDesc* attn = (const TransformerAttentionDesc*)blocks[i].second.get();
      headDim = attn->qHeadDim;
      vHeadDim = attn->vHeadDim;
      numHeads = attn->numHeads;
      numKVHeads = attn->numKVHeads;
    }
    else if(blocks[i].first == TRANSFORMER_FFN_BLOCK_KIND) {
      const TransformerFFNDesc* ffn = (const TransformerFFNDesc*)blocks[i].second.get();
      ffnChannels = ffn->ffnChannels;
    }
    else if(blocks[i].first == NESTED_BOTTLENECK_BLOCK_KIND) {
      const NestedBottleneckResidualBlockDesc* nbt = (const NestedBottleneckResidualBlockDesc*)blocks[i].second.get();
      findTransformerInfo(nbt->blocks, headDim, vHeadDim, numHeads, numKVHeads, ffnChannels);
    }
  }
}

OpenCLTuner::ModelInfoForTuning OpenCLTuner::ModelInfoForTuning::ofDesc(const ModelDesc* desc) {
  OpenCLTuner::ModelInfoForTuning modelInfo;
  modelInfo.maxConvChannels1x1 = desc->maxConvChannels(1,1);
  modelInfo.maxConvChannels3x3 = desc->maxConvChannels(3,3);
  modelInfo.trunkNumChannels = desc->trunk.trunkNumChannels;
  modelInfo.midNumChannels = desc->trunk.midNumChannels;
  modelInfo.regularNumChannels = desc->trunk.regularNumChannels;
  modelInfo.gpoolNumChannels = desc->trunk.gpoolNumChannels;
  modelInfo.modelVersion = desc->modelVersion;
  modelInfo.transformerHeadDim = 0;
  modelInfo.transformerVHeadDim = 0;
  modelInfo.transformerNumHeads = 0;
  modelInfo.transformerNumKVHeads = 0;
  modelInfo.transformerFFNChannels = 0;
  findTransformerInfo(
    desc->trunk.blocks,
    modelInfo.transformerHeadDim, modelInfo.transformerVHeadDim,
    modelInfo.transformerNumHeads, modelInfo.transformerNumKVHeads,
    modelInfo.transformerFFNChannels
  );
  return modelInfo;
}

// Batch element b is located at b * inputStride for inputVec and b * filterStride for filterVec and b * outputStride for writing to outBase.
// Each batch element in the input is a subtensor of shape in row-major (e.g. default numpy) convention [kSize, mSize]
// Each batch element in the filter is a subtensor of shape in row-major (e.g. default numpy) convention [kSize, nSize]
// The output will write subtensor of shape [nSize, mSize]
static void cpuBatchedMatMul(
  const std::vector<float>& inputVec,
  const std::vector<float>& filterVec,
  float* outBase,
  int batchSize,
  int mSize, int nSize, int kSize,
  int inputStride, int filterStride, int outputStride
) {
  for(int b = 0; b<batchSize; b++) {
    for(int m2 = 0; m2<mSize; m2 += 16) {
      for(int n2 = 0; n2<nSize; n2 += 16) {
        //Zero out target
        for(int m = m2; m<m2+16 && m<mSize; m++) {
          for(int n = n2; n<n2+16 && n<nSize; n++) {
            outBase[b * outputStride + (m + n * mSize)] = 0.0f;
          }
        }
        for(int k = 0; k<kSize; k++) {
          for(int m = m2; m<m2+16 && m<mSize; m++) {
            for(int n = n2; n<n2+16 && n<nSize; n++) {
              outBase[b * outputStride + (m + n * mSize)] += inputVec[b * inputStride + (m + k * mSize)] * filterVec[b * filterStride + (n + k * nSize)];
            }
          }
        }
      }
    }
  }
}

// Describes one test case for matmul tuning: a (inChannels, outChannels) pair with a weight.
struct GemmTuneCase {
  int inChannels;
  int outChannels;
  double weight;
};

// Build the list of test cases for matmul tuning based on model info.
// If includeTransformerCases is true and the model has transformer blocks, includes
// additional cases for Q/K/V projection and FFN channel sizes.
static vector<GemmTuneCase> getGemmTuneCases(
  const OpenCLTuner::ModelInfoForTuning& modelInfo,
  bool includeTransformerCases,
  bool use3x3 = false
) {
  // Compute max conv channels for a "worst case" square matmul test case
  int maxConvChannels = use3x3 ? modelInfo.maxConvChannels3x3 : modelInfo.maxConvChannels1x1;
  maxConvChannels = std::max(modelInfo.trunkNumChannels, maxConvChannels);
  maxConvChannels = std::max(modelInfo.midNumChannels, maxConvChannels);
  maxConvChannels = std::max(modelInfo.regularNumChannels, maxConvChannels);
  maxConvChannels = std::max(modelInfo.gpoolNumChannels, maxConvChannels);

  vector<GemmTuneCase> cases;
  // Warmup case (weight 0)
  cases.push_back({modelInfo.trunkNumChannels, modelInfo.midNumChannels, 0});
  // Standard conv cases
  cases.push_back({modelInfo.trunkNumChannels, modelInfo.midNumChannels, 1});
  cases.push_back({modelInfo.midNumChannels, modelInfo.trunkNumChannels, 1});
  cases.push_back({modelInfo.trunkNumChannels, modelInfo.regularNumChannels, 0.2});
  cases.push_back({modelInfo.trunkNumChannels, modelInfo.gpoolNumChannels, 0.2});
  cases.push_back({maxConvChannels, maxConvChannels, 1});
  // Transformer projection cases
  if(includeTransformerCases && modelInfo.transformerNumHeads > 0) {
    int transformerQKC = modelInfo.transformerNumHeads * modelInfo.transformerHeadDim;
    int transformerVC = modelInfo.transformerNumKVHeads * modelInfo.transformerVHeadDim;
    int transformerFFNC = modelInfo.transformerFFNChannels;
    cases.push_back({modelInfo.midNumChannels, transformerQKC, 1.0});
    cases.push_back({transformerVC, modelInfo.midNumChannels, 1.0});
    cases.push_back({modelInfo.midNumChannels, transformerFFNC, 1.0});
    cases.push_back({transformerFFNC, modelInfo.midNumChannels, 1.0});
  }
  return cases;
}

// Compute the max channel size across all tune cases.
static int getMaxChannelsFromTuneCases(const vector<GemmTuneCase>& tuneCases) {
  int maxChannels = 0;
  for(const auto& tc : tuneCases) {
    maxChannels = std::max(maxChannels, tc.inChannels);
    maxChannels = std::max(maxChannels, tc.outChannels);
  }
  return maxChannels;
}

// CPU reference implementation of global pooling with mask.
// Matches gPoolChannelsNCHWMask kernel output: for each (n,c), produces 3 values:
// [mean, mean*(sqrt(maskSum)-14)*0.1, max_with_mask_penalty]
// Input shape in row-major (e.g. default numpy) convention: [batchSize, numChannels, xySize]
// Output shape in row-major (e.g. default numpy) convention: [batchSize, 3, numChannels]
static void cpuGPool(
  const std::vector<float>& inputVec,
  float* outBase,
  int batchSize,
  int numChannels,
  int xySize,
  float maskSum  // all positions valid, so maskSum = xySize
) {
  float sqrtMaskSum = sqrt(maskSum);
  for(int n = 0; n < batchSize; n++) {
    for(int c = 0; c < numChannels; c++) {
      float sum = 0.0f;
      float maxVal = -1.0f;
      for(int xy = 0; xy < xySize; xy++) {
        int idx = (n * numChannels + c) * xySize + xy;
        float v = inputVec[idx];
        sum += v;
        // mask is 1.0 everywhere, so v + (1.0 - 1.0) = v
        maxVal = std::max(maxVal, v);
      }
      float mean = sum / maskSum;
      int outIdx = n * numChannels * 3 + c;
      outBase[outIdx] = mean;
      outBase[outIdx + numChannels] = mean * (sqrtMaskSum - 14.0f) * 0.1f;
      outBase[outIdx + numChannels * 2] = maxVal;
    }
  }
}

// CPU reference implementation of scaled dot-product attention.
// Matches the naive attention kernel exactly.
// Shapes in row-major (e.g. default numpy) convention:
// Q: [batchSize*numHeads, headDim, seqLen]
// K: [batchSize*numKVHeads, headDim, seqLen],
// V: [batchSize*numKVHeads, vHeadDim, seqLen],
// output: [batchSize*numHeads, vHeadDim, seqLen]
// mask: all 1.0 (all positions valid)
static void cpuAttention(
  const std::vector<float>& qVec,
  const std::vector<float>& kVec,
  const std::vector<float>& vVec,
  float* outBase,
  int batchSize,
  int numHeads,
  int numKVHeads,
  int headDim,
  int vHeadDim,
  int seqLen,
  float scale
) {
  for(int bh = 0; bh < batchSize * numHeads; bh++) {
    int n = bh / numHeads;
    int h = bh % numHeads;
    int kvh = h / (numHeads / numKVHeads);
    int kvBase = n * numKVHeads + kvh;

    for(int qPos = 0; qPos < seqLen; qPos++) {
      // Online softmax over key positions
      float runningMax = -1e30f;
      float runningSum = 0.0f;
      std::vector<float> acc(vHeadDim, 0.0f);

      for(int kPos = 0; kPos < seqLen; kPos++) {
        float dot = 0.0f;
        for(int d = 0; d < headDim; d++) {
          float qVal = qVec[(bh * headDim + d) * seqLen + qPos];
          float kVal = kVec[(kvBase * headDim + d) * seqLen + kPos];
          dot += qVal * kVal;
        }
        dot *= scale;

        float newMax = std::max(runningMax, dot);
        float expOldMax = exp(runningMax - newMax);
        float expCur = exp(dot - newMax);

        for(int d = 0; d < vHeadDim; d++)
          acc[d] *= expOldMax;
        runningSum = runningSum * expOldMax + expCur;
        runningMax = newMax;

        for(int d = 0; d < vHeadDim; d++) {
          float vVal = vVec[(kvBase * vHeadDim + d) * seqLen + kPos];
          acc[d] += expCur * vVal;
        }
      }

      float invSum = (runningSum > 0.0f) ? (1.0f / runningSum) : 0.0f;
      for(int d = 0; d < vHeadDim; d++) {
        outBase[(bh * vHeadDim + d) * seqLen + qPos] = acc[d] * invSum;
      }
    }
  }
}


void TuneSession::tuneXGemmDirect(
  OpenCLTuneParams currentConfig, OpenCLTuneParams& tunedConfig,
  double& bestKernelsPerSecond
) const {
  out << "------------------------------------------------------" << endl;
  out << "Tuning xGemmDirect for 1x1 convolutions and matrix mult" << endl;

  using P = OpenCLParams::XGemmDirectParams;
  auto configs = candidates(currentConfig,&OpenCLTuneParams::xGemmDirect,full,{
    {&P::WGD, {8,16,32}, {8,16,32,64}},
    {&P::MDIMCD, {8,16,32}},
    {&P::NDIMCD, {8,16,32}},
    {&P::MDIMAD, {8,16,32}},
    {&P::NDIMBD, {8,16,32}},
    {&P::KWID, {2,8}, {2,8,16}},
    {&P::VWMD, {2,4}, {1,2,4,8}},
    {&P::VWND, {2,4}, {1,2,4,8}},
    {&P::PADA, {1}},
    {&P::PADB, {1}},
  });
  shuffleConfigs(configs);

  OpenCLTuneParams referenceConfig = currentConfig;
  referenceConfig.xGemmDirect = untunedConfig.xGemmDirect;
  OpenCLTuneParams slightlyTunedConfig = referenceConfig;
  slightlyTunedConfig.xGemmDirect.MDIMCD = 8;
  slightlyTunedConfig.xGemmDirect.NDIMCD = 8;
  slightlyTunedConfig.xGemmDirect.MDIMAD = 8;
  slightlyTunedConfig.xGemmDirect.NDIMBD = 8;
  OpenCLTuneParams slightlyTunedConfig2 = slightlyTunedConfig;
  slightlyTunedConfig2.xGemmDirect.WGD = 16;

  configs.insert(configs.begin(),slightlyTunedConfig2);
  configs.insert(configs.begin(),slightlyTunedConfig);
  configs.insert(configs.begin(),currentConfig);

  auto getDesc = [](const OpenCLTuneParams& cfg) { return cfg.xGemmDirect.desc(); };

  auto test = [&](const OpenCLTuneParams& cfg, vector<float>& ret, bool computeOnCPU) {
    OpenCLTuneAccums accums;

    cl_int err;
    OwnedKernel kernel = compile(
      accums,"xgemmDirectProgram","XgemmDirectStridedBatchedNN",
      OpenCLKernels::xgemmDirect,cfg.xGemmDirect.compileOptions() + " -DROUTINE_GEMMSTRIDEDBATCHED"
    );
    if(!kernel)
      return accums;

    bool includeTransformerCases = true; // xGemmDirect is used for transformer projections
    vector<GemmTuneCase> tuneCases = getGemmTuneCases(modelInfo, includeTransformerCases);
    int maxChannels = getMaxChannelsFromTuneCases(tuneCases);

    // xGemmDirect is tuned before tensor core usage is determined, and most spatial uses of
    // this kernel are superseded if tensor cores are enabled for 1x1. Use unpadded size.
    int paddedNNXYLen = nnXLen * nnYLen;
    int inputNumFloatsUpperBound = batchSize*paddedNNXYLen*maxChannels;
    int outputNumFloatsUpperBound = batchSize*paddedNNXYLen*maxChannels;
    int filterNumFloatsUpperBound = maxChannels * maxChannels;
    vector<float> inputVec;
    vector<float> filterVec;
    // Input and filter are unstructured (i.e. shapeless), they're simply filled with as much data as the largest rep
    // could need and different reps may slice them differently.
    OwnedBuffer input = randomReadOnlyBufferFloat("tuneXGemmDirectInput", context, inputNumFloatsUpperBound, 1.0, inputVec);
    OwnedBuffer filter = randomReadOnlyBufferFloat("tuneXGemmDirectFilter", context, filterNumFloatsUpperBound, 1.0 / sqrt(maxChannels), filterVec);
    OwnedBuffer output = createReadWriteBufferFloatZeros(context, outputNumFloatsUpperBound);
    const int numToRecord = (int)tuneCases.size();
    const int reps = numToRecord * 3;
    ret.clear();
    ret.resize(outputNumFloatsUpperBound*numToRecord, 0.0f);
    float* retBase = ret.data();
    for(int i = 0; i<reps; i++) {
      const GemmTuneCase& tc = tuneCases[i % numToRecord];
      int inChannels = tc.inChannels;
      int outChannels = tc.outChannels;
      double weight = tc.weight;

      // From here set up and call kernel consistent with shapes:
      // Input shape: [batchSize, inChannels, paddedNNXYLen]
      // Filter shape: [inChannels, outChannels]
      // Output shape: [batchSize, outChannels, paddedNNXYLen]
      int filterStride = 0; //Reuse same filter for all matrices in batch
      int inputStride = paddedNNXYLen * inChannels;
      int outputStride = paddedNNXYLen * outChannels;

      if(computeOnCPU) {
        if(i >= numToRecord)
          continue;
        cpuBatchedMatMul(inputVec,filterVec,retBase,batchSize,paddedNNXYLen,outChannels,inChannels,inputStride,filterStride,outputStride);
        retBase += batchSize * outChannels * paddedNNXYLen;
        continue;
      }

      cl_event event = nullptr;
      err = doStridedBatchedXGemmDirect_KM_KN_NM(
        kernel,
        commandQueue,
        cfg,
        paddedNNXYLen, outChannels, inChannels,
        inputStride, filterStride, outputStride,
        input, filter, output,
        batchSize,
        &event
      );

      accums.countResultAndFreeEvent(err,event,weight);
      if(accums.bad)
        break; // Kill the loop and return what we have, if things are bad doesn't matter if ret is shorter.

      if(i < numToRecord) {
        blockingReadBuffer(commandQueue, output, batchSize * outChannels * paddedNNXYLen, retBase);
        retBase += batchSize * outChannels * paddedNNXYLen;
      }
    }

    size_t finalRetSize = retBase - ret.data();
    ret.resize(finalRetSize);

    return accums;
  };

  bool stopOnReferenceImplFail = false;
  bestKernelsPerSecond = 0.0;
  testAllConfigs(
    stopOnReferenceImplFail,std::move(configs),currentConfig,referenceConfig,
    /*errorToleranceScale=*/0.01,getDesc,test,bestKernelsPerSecond
  );
  tunedConfig = currentConfig;
}

template<class P>
OpenCLTuneAccums TuneSession::testBatchedGemm(
  const OpenCLTuneParams& cfg, P OpenCLTuneParams::*group, bool useFP16Storage, bool useFP16Compute,
  vector<float>& ret, bool computeOnCPU
) const {
  OpenCLTuneAccums accums;

  constexpr bool wmma = std::is_same_v<P,OpenCLParams::HGemmWmmaParams>;
  const auto& gemm = cfg.*group;
  string options = gemm.compileOptions();
  if(useFP16Storage)
    options += OpenCLKernels::fp16StorageDefine;
  if(useFP16Compute)
    options += OpenCLKernels::fp16ComputeDefine;
  cl_int err;
  OwnedKernel kernel = compile(
    accums,wmma ? "hgemmWmmaProgram" : "xgemmProgram",wmma ? "hgemmWmmaBatched" : "XgemmBatched",
    wmma ? OpenCLKernels::hgemmWmma : OpenCLKernels::xgemm,options
  );
  if(!kernel)
    return accums;

  int numTilesX = (nnXLen + cfg.conv3x3.OUTTILE_XSIZE - 1) / cfg.conv3x3.OUTTILE_XSIZE;
  int numTilesY = (nnYLen + cfg.conv3x3.OUTTILE_YSIZE - 1) / cfg.conv3x3.OUTTILE_YSIZE;
  int numTilesTotal = batchSize * numTilesX * numTilesY;

  int inTileXSize = cfg.conv3x3.INTILE_XSIZE;
  int inTileYSize = cfg.conv3x3.INTILE_YSIZE;
  int inTileXYSize = inTileXSize * inTileYSize;

  vector<GemmTuneCase> tuneCases = getGemmTuneCases(modelInfo, /*includeTransformerCases=*/false, /*use3x3=*/true);
  int maxChannels = getMaxChannelsFromTuneCases(tuneCases);

  int numTilesTotalPadded = roundUpToMultipleInt(numTilesTotal,gemm.MWG);
  int maxOutChannelsPadded = roundUpToMultipleInt(maxChannels,gemm.NWG);
  int maxInChannelsPadded = roundUpToMultipleInt(maxChannels,gemm.KWG);

  int outputNumFloatsUpperBound = numTilesTotalPadded * maxOutChannelsPadded * inTileXYSize;
  vector<float> inputVec;
  vector<float> filterVec;
  // Input and filter are unstructured (i.e. shapeless), they're simply filled with as much data as the largest rep
  // could need and different reps may slice them differently.
  auto paddedBuffer = useFP16Storage ? randomReadOnly3dPaddedBufferHalf : randomReadOnly3dPaddedBufferFloat;
  OwnedBuffer input = paddedBuffer(
    wmma ? "tuneHGemmWmma3x3Input" : "tuneXGemm3x3Input", context, inTileXYSize,
    maxChannels, maxInChannelsPadded, numTilesTotal, numTilesTotalPadded, 1.0, inputVec);
  OwnedBuffer filter = paddedBuffer(
    wmma ? "tuneHGemmWmma3x3Filter" : "tuneXGemm3x3Filter", context, inTileXYSize,
    maxChannels, maxInChannelsPadded, maxChannels, maxOutChannelsPadded, 1.0 / sqrt(maxChannels * 3 * 3), filterVec);
  OwnedBuffer output = useFP16Storage ? createReadWriteBufferHalfZeros(context,outputNumFloatsUpperBound)
                                 : createReadWriteBufferFloatZeros(context,outputNumFloatsUpperBound);
  const int numToRecord = (int)tuneCases.size();
  // The CPU needs one result per shape. On GPU run the same three
  // repetitions for timing, but read back only the first repetition.
  const int reps = computeOnCPU ? numToRecord : numToRecord * 3;
  vector<float> padded;
  ret.clear();
  ret.reserve((size_t)outputNumFloatsUpperBound*numToRecord);
  for(int i = 0; i<reps; i++) {
    const GemmTuneCase& tc = tuneCases[i % numToRecord];
    int inChannels = tc.inChannels;
    int outChannels = tc.outChannels;
    double weight = tc.weight;

    // From here set up and call kernel consistent with shapes (in Winograd tile space):
    // Input shape: [inTileXYSize, inChannelsPadded, numTilesTotalPadded]
    // Filter shape: [inTileXYSize, outChannelsPadded, inChannelsPadded]
    // Output shape: [inTileXYSize, outChannelsPadded, numTilesTotalPadded]
    // Batched over the inTileXYSize dimension.
    int outChannelsPadded = roundUpToMultipleInt(outChannels, gemm.NWG);
    int inChannelsPadded = roundUpToMultipleInt(inChannels, gemm.KWG);

    if(!computeOnCPU) {
      cl_event event = nullptr;
      if constexpr(wmma) {
        err = doBatchedHGemmWmma_KM_KN_NM(
          kernel,commandQueue,cfg,numTilesTotalPadded,outChannelsPadded,inChannelsPadded,
          input,filter,output,inTileXYSize,&event);
      }
      else {
        err = doBatchedXGemm_KM_KN_NM(
          kernel,commandQueue,gemm,numTilesTotalPadded,outChannelsPadded,inChannelsPadded,
          input,filter,output,inTileXYSize,&event);
      }
      accums.countResultAndFreeEvent(err,event,weight);
      if(accums.bad)
        break;
      if(i >= numToRecord)
        continue;
    }

    padded.resize((size_t)inTileXYSize * outChannelsPadded * numTilesTotalPadded);
    if(computeOnCPU)
      cpuBatchedMatMul(
        inputVec,filterVec,padded.data(),inTileXYSize,numTilesTotalPadded,outChannelsPadded,inChannelsPadded,
        numTilesTotalPadded*inChannelsPadded,outChannelsPadded*inChannelsPadded,numTilesTotalPadded*outChannelsPadded
      );
    else
      blockingReadBuffer(commandQueue,output,padded.size(),padded.data(),useFP16Storage);

    for(int n = 0; n<inTileXYSize; n++) {
      for(int y = 0; y<outChannels; y++) {
        const float* row = padded.data() + numTilesTotalPadded * (y + outChannelsPadded * n);
        ret.insert(ret.end(),row,row+numTilesTotal);
      }
    }
  }

  return accums;
}

bool TuneSession::tuneXGemm(
  OpenCLTuneParams currentConfig, bool useFP16Storage,
  OpenCLTuneParams& tunedConfig, double& bestKernelsPerSecond
) const {
  return tuneConvolutionGemm(currentConfig,useFP16Storage,false,tunedConfig,bestKernelsPerSecond);
}

bool TuneSession::tuneXGemm16(
  OpenCLTuneParams currentConfig, OpenCLTuneParams& tunedConfig,
  double& bestKernelsPerSecond
) const {
  return tuneConvolutionGemm(currentConfig,true,true,tunedConfig,bestKernelsPerSecond);
}

bool TuneSession::tuneConvolutionGemm(
  OpenCLTuneParams currentConfig, bool useFP16Storage, bool useFP16Compute,
  OpenCLTuneParams& tunedConfig, double& bestKernelsPerSecond
) const {
  out << "------------------------------------------------------" << endl;
  if(useFP16Compute)
    out << "Tuning xGemm16 for convolutions" << endl;
  else if(useFP16Storage)
    out << "Tuning xGemm for convolutions - trying with FP16 storage" << endl;
  else
    out << "Tuning xGemm for convolutions" << endl;

  using P = OpenCLParams::XGemmParams;
  const auto group = useFP16Compute ? &OpenCLTuneParams::xGemm16 : &OpenCLTuneParams::xGemm;
  auto configs = candidates(currentConfig,group,full,{
    {&P::MWG, {16,32,64}, {8,16,32,64,128}},
    {&P::NWG, {16,32,64}, {8,16,32,64,128}},
    {&P::KWG, {16,32}, {8,16,32}},
    {&P::MDIMC, {8,16,32}},
    {&P::NDIMC, {8,16,32}},
    {&P::MDIMA, {8,16,32}},
    {&P::NDIMB, {8,16,32}},
    {&P::KWI, {2}, {2,8}},
    {&P::VWM, {2,4}, {1,2,4,8}},
    {&P::VWN, {2,4}, {1,2,4,8}},
    {&P::STRM, {0}},
    {&P::STRN, {0}},
    {&P::SA, {0,1}},
    {&P::SB, {0,1}},
  }, &P::isSimple);
  shuffleConfigs(configs);

  OpenCLTuneParams referenceConfig = currentConfig;
  referenceConfig.*group = untunedConfig.*group;

  OpenCLTuneParams small = referenceConfig;
  auto& p = small.*group;
  p.MDIMC = p.NDIMC = p.MDIMA = p.NDIMB = 8;
  OpenCLTuneParams medium = small;
  auto& m = medium.*group;
  m.MWG = m.NWG = m.KWG = 16;
  configs.insert(configs.begin(),{currentConfig,small,medium});

  auto getDesc = [group](const OpenCLTuneParams& cfg) { return (cfg.*group).desc(); };
  auto test = [&](const OpenCLTuneParams& cfg, vector<float>& ret, bool computeOnCPU) {
    return testBatchedGemm(cfg,group,useFP16Storage,useFP16Compute,ret,computeOnCPU);
  };

  bool stopOnReferenceImplFail = useFP16Storage;
  bestKernelsPerSecond = 0.0;
  bool suc = testAllConfigs(
    stopOnReferenceImplFail,std::move(configs),currentConfig,referenceConfig,
    /*errorToleranceScale=*/0.005,getDesc,test,bestKernelsPerSecond
  );
  if(suc || !useFP16Compute)
    tunedConfig = currentConfig;
  return suc;
}

bool TuneSession::tuneHGemmWmma(
  OpenCLTuneParams currentConfig, OpenCLTuneParams& tunedConfig,
  double& bestKernelsPerSecond
) const {
  out << "------------------------------------------------------" << endl;
  out << "Tuning hGemmWmma for convolutions" << endl;

  using P = OpenCLParams::HGemmWmmaParams;
  auto configs = candidates(currentConfig,&OpenCLTuneParams::hGemmWmma,full,{
    {&P::MWG, {16,32,64}, {16,32,64,128}},
    {&P::NWG, {16,32,64}, {16,32,64,128}},
    {&P::KWG, {16,32,64}},
    {&P::MWAVE, {8,16,32,64}},
    {&P::NWAVE, {8,16,32,64}},
    {&P::MWARP, {8,16,32}},
    {&P::NWARP, {8,16,32}},
    {&P::VWM, {2,4}, {2,4,8}},
    {&P::VWN, {2,4}, {2,4,8}},
    {&P::SA, {0,1}},
    {&P::SB, {0,1}},
  }, &P::isSimple);
  shuffleConfigs(configs);

  OpenCLTuneParams referenceConfig = currentConfig;
  referenceConfig.hGemmWmma = untunedConfig.hGemmWmma;

  configs.insert(configs.begin(),currentConfig);

  auto getDesc = [](const OpenCLTuneParams& cfg) { return cfg.hGemmWmma.desc(); };

  auto test = [&](const OpenCLTuneParams& cfg, vector<float>& ret, bool computeOnCPU) {
    return testBatchedGemm(cfg,&OpenCLTuneParams::hGemmWmma,true,false,ret,computeOnCPU);
  };

  bool stopOnReferenceImplFail = true;
  bestKernelsPerSecond = 0.0;
  bool suc = testAllConfigs(
    stopOnReferenceImplFail,std::move(configs),currentConfig,referenceConfig,
    /*errorToleranceScale=*/0.002,getDesc,test,bestKernelsPerSecond
  );
  if(suc) {
    tunedConfig = currentConfig;
  }
  return suc;
}

bool TuneSession::tuneHGemmWmmaNCHW(
  OpenCLTuneParams currentConfig, OpenCLTuneParams& tunedConfig,
  double& bestKernelsPerSecond
) const {
  out << "------------------------------------------------------" << endl;
  out << "Tuning hGemmWmmaNCHW for 1x1 convolutions" << endl;

  using P = OpenCLParams::HGemmWmmaNCHWParams;
  auto configs = candidates(currentConfig,&OpenCLTuneParams::hGemmWmmaNCHW,full,{
    {&P::MWG, {16,32,64}, {16,32,64,128}},
    {&P::NWG, {16,32}},
    {&P::KWG, {16,32,64}},
    {&P::MWAVE, {8,16,32,64}},
    {&P::NWAVE, {8,16,32}},
    {&P::MWARP, {8,16}},
    {&P::NWARP, {16,32}},
    {&P::VWM, {1,2,4}, {1,2,4,8}},
    {&P::VWN, {2,4}, {2,4,8}},
    {&P::SB, {0,1}},
  }, &P::isSimple);
  shuffleConfigs(configs);

  OpenCLTuneParams referenceConfig = currentConfig;
  referenceConfig.hGemmWmmaNCHW.MWG = untunedConfig.hGemmWmmaNCHW.MWG;
  referenceConfig.hGemmWmmaNCHW.NWG = untunedConfig.hGemmWmmaNCHW.NWG;
  referenceConfig.hGemmWmmaNCHW.KWG = untunedConfig.hGemmWmmaNCHW.KWG;
  referenceConfig.hGemmWmmaNCHW.MWAVE = untunedConfig.hGemmWmmaNCHW.MWAVE;
  referenceConfig.hGemmWmmaNCHW.NWAVE = untunedConfig.hGemmWmmaNCHW.NWAVE;
  referenceConfig.hGemmWmmaNCHW.MWARP = untunedConfig.hGemmWmmaNCHW.MWARP;
  referenceConfig.hGemmWmmaNCHW.NWARP = untunedConfig.hGemmWmmaNCHW.NWARP;
  referenceConfig.hGemmWmmaNCHW.VWM = untunedConfig.hGemmWmmaNCHW.VWM;
  referenceConfig.hGemmWmmaNCHW.VWN = untunedConfig.hGemmWmmaNCHW.VWN;
  referenceConfig.hGemmWmmaNCHW.SB = untunedConfig.hGemmWmmaNCHW.SB;

  configs.insert(configs.begin(),currentConfig);

  auto getDesc = [](const OpenCLTuneParams& cfg) { return cfg.hGemmWmmaNCHW.desc(); };

  auto test = [&](const OpenCLTuneParams& cfg, vector<float>& ret, bool computeOnCPU) {
    OpenCLTuneAccums accums;

    cl_int err;
    OwnedKernel kernel = compile(
      accums,"hgemmWmmaNCHWProgram","hgemmWmmaNCHW",
      OpenCLKernels::hgemmWmmaNCHW,cfg.hGemmWmmaNCHW.compileOptions() + OpenCLKernels::fp16StorageDefine
    );
    if(!kernel)
      return accums;

    bool includeTransformerCases = true; // hGemmWmmaNCHW is used for transformer projections
    vector<GemmTuneCase> tuneCases = getGemmTuneCases(modelInfo, includeTransformerCases);
    int maxChannels = roundUpToMultipleInt(getMaxChannelsFromTuneCases(tuneCases), cfg.hGemmWmmaNCHW.getRequiredCDivisor());

    // Use paddedNNXYLen matching what the real code does.
    // Use MAX_MWARP so the buffer works for all MWARP values the tuner will try.
    int hwSize = roundUpToMultipleInt(nnXLen * nnYLen, std::max(16, OpenCLParams::HGemmWmmaNCHWParams::MAX_MWARP));
    int outputNumFloatsUpperBound = batchSize * maxChannels * hwSize;
    vector<float> inputVec;
    vector<float> filterVec;
    // Input and filter are unstructured (i.e. shapeless), they're simply filled with as much data as the largest rep
    // could need and different reps may slice them differently.
    OwnedBuffer input = randomReadOnly3dPaddedBufferHalf(
      "tuneHGemmWmma3x3Input", context, batchSize, maxChannels, maxChannels, hwSize, hwSize, 1.0, inputVec);
    OwnedBuffer filter = randomReadOnly3dPaddedBufferHalf(
      "tuneHGemmWmma3x3Filter", context, batchSize, maxChannels, maxChannels, maxChannels, maxChannels, 1.0 / sqrt(maxChannels), filterVec);
    OwnedBuffer output = createReadWriteBufferHalfZeros(context, outputNumFloatsUpperBound);
    const int numToRecord = (int)tuneCases.size();
    const int reps = numToRecord * 3;
    ret.clear();
    ret.resize(outputNumFloatsUpperBound*numToRecord, 0.0f);
    float* retBase = ret.data();
    for(int i = 0; i<reps; i++) {
      const GemmTuneCase& tc = tuneCases[i % numToRecord];
      int inChannels = tc.inChannels;
      int outChannels = tc.outChannels;
      double weight = tc.weight;

      // From here set up and call kernel consistent with shapes:
      // Input shape: [batchSize, inChannelsPadded, hwSize] where hwSize is already padded
      // Filter shape: [inChannelsPadded, outChannelsPadded]
      // Output shape: [batchSize, outChannelsPadded, hwSize]
      int outChannelsPadded = roundUpToMultipleInt(outChannels, cfg.hGemmWmmaNCHW.getRequiredCDivisor());
      int inChannelsPadded = roundUpToMultipleInt(inChannels, cfg.hGemmWmmaNCHW.getRequiredCDivisor());

      if(computeOnCPU) {
        if(i >= numToRecord)
          continue;
        // Compute into a temporary padded buffer and then compact out the padding.
        vector<float> padded(batchSize * outChannelsPadded * hwSize, 0.0f);
        cpuBatchedMatMul(
          inputVec,filterVec,padded.data(),batchSize,hwSize,outChannelsPadded,inChannelsPadded,
          hwSize*inChannelsPadded,0,hwSize*outChannelsPadded
        );
        for(int n = 0; n<batchSize; n++)
          for(int y = 0; y<outChannels; y++)
            for(int x = 0; x<hwSize; x++)
              *(retBase++) = padded[x + hwSize * (y + outChannelsPadded * n)];
        continue;
      }

      // WMMA matmul on pre-padded input (no separate pad step needed)
      cl_event event = nullptr;
      err = doHGemmWmma_NCHW_ICOC(
        kernel,
        commandQueue,
        cfg,
        batchSize, inChannelsPadded, hwSize, outChannelsPadded,
        input, filter, output,
        &event
      );

      accums.countResultAndFreeEvent(err,event,weight);
      if(accums.bad)
        break; // Kill the loop and return what we have, if things are bad doesn't matter if ret is shorter.

      if(i < numToRecord) {
        // Read back the output.
        vector<float> padded(batchSize * outChannelsPadded * hwSize, 0.0f);
        blockingReadBufferHalfToFloat(commandQueue, output, batchSize * outChannelsPadded * hwSize, padded.data());
        for(int n = 0; n<batchSize; n++)
          for(int y = 0; y<outChannels; y++)
            for(int x = 0; x<hwSize; x++)
              *(retBase++) = padded[x + hwSize * (y + outChannelsPadded * n)];
      }
    }

    size_t finalRetSize = retBase - ret.data();
    ret.resize(finalRetSize);

    return accums;
  };

  bool stopOnReferenceImplFail = true;
  bestKernelsPerSecond = 0.0;

  bool suc = testAllConfigs(
    stopOnReferenceImplFail,std::move(configs),currentConfig,referenceConfig,
    /*errorToleranceScale=*/0.002,getDesc,test,bestKernelsPerSecond
  );
  if(suc) {
    tunedConfig = currentConfig;
  }
  return suc;
}


// For repeated kernels the input does not change. Compute one CPU reference
// and replicate it in the same order as the recorded GPU results.
template<class Compute>
static void cpuSamples(vector<float>& ret, size_t width, int count, Compute compute) {
  ret.assign(width*count,0.0f);
  compute(ret.data());
  for(int i = 1; i<count; i++)
    std::copy_n(ret.data(),width,ret.data()+i*width);
}

// Two passes with identical warm-up weights; read back only the first.
// A failed launch never contributes an uninitialized row.
template<class Run>
static void runSamples(OpenCLTuneAccums& accums, vector<float>& ret, size_t width, int count, Run run) {
  ret.assign(width*count,0.0f);
  for(int i = 0; i<2*count; i++) {
    const int sample = i % count;
    run(sample,sample == 0 ? 0.0 : 1.0,i < count ? ret.data()+i*width : nullptr);
    if(accums.bad) {
      ret.resize(width*std::min(i,count));
      break;
    }
  }
}



void TuneSession::tuneTransform(OpenCLTuneParams& cfg, const string& options) const {
  tuneWinograd(cfg,options,false);
}
void TuneSession::tuneUntransform(OpenCLTuneParams& cfg, const string& options) const {
  tuneWinograd(cfg,options,true);
}

void TuneSession::tuneWinograd(OpenCLTuneParams& current, const string& fpOptions, bool inverse) const {
  const char* name = inverse ? "untransform" : "transform";
  out << "------------------------------------------------------" << endl;
  out << "Tuning winograd " << name << " for convolutions" << endl;

  using P = OpenCLParams::Conv3x3Params;
  auto configs = inverse ?
    candidates(current,&OpenCLTuneParams::conv3x3,full,{
      {&P::untransLocalSize0, {1,2,8,16,32}, {1,2,4,8,16,32,64}},
      {&P::untransLocalSize1, {1,2,4,16,32}, {1,2,4,8,16,32,64}},
      {&P::untransLocalSize2, {1,2,4,8,16}, {1,2,4,8,16,32}},
    }) :
    candidates(current,&OpenCLTuneParams::conv3x3,full,{
      {&P::transLocalSize0, {1,2,4,8,16,32,64,128}},
      {&P::transLocalSize1, {1,2,4,8,16,32}, {1,2,4,8,16,32,64}},
    });
  shuffleConfigs(configs);
  configs.insert(configs.begin(),current);

  // Reset only the direction under test. Preserve all previously tuned fields.
  OpenCLTuneParams reference = current;
  const auto& initial = untunedConfig.conv3x3;
  auto& ref = reference.conv3x3;
  if(inverse) {
    ref.untransLocalSize0 = initial.untransLocalSize0;
    ref.untransLocalSize1 = initial.untransLocalSize1;
    ref.untransLocalSize2 = initial.untransLocalSize2;
  }
  else {
    ref.transLocalSize0 = initial.transLocalSize0;
    ref.transLocalSize1 = initial.transLocalSize1;
  }

  auto getDesc = [inverse](const OpenCLTuneParams& cfg) {
    return inverse ? cfg.conv3x3.untransDesc() : cfg.conv3x3.transDesc();
  };
  auto test = [&](const OpenCLTuneParams& cfg, vector<float>& ret, bool computeOnCPU) {
    OpenCLTuneAccums accums;
    // Only work-group geometry changes; use the first GPU result as reference.
    if(computeOnCPU) {
      accums.bad = true;
      return accums;
    }
    const auto& tile = cfg.conv3x3;
    OwnedKernel kernel = compile(
      accums,inverse ? "winogradConv3x3NCHWUntransformProgram" : "winogradConv3x3NCHWTransformProgram",
      name,inverse ? OpenCLKernels::winogradUntransformNCHW : OpenCLKernels::winogradTransformNCHW,
      tile.compileOptions() + fpOptions);
    if(!kernel)
      return accums;

    const int tilesX = (nnXLen + tile.OUTTILE_XSIZE - 1) / tile.OUTTILE_XSIZE;
    const int tilesY = (nnYLen + tile.OUTTILE_YSIZE - 1) / tile.OUTTILE_YSIZE;
    const int trunk = modelInfo.trunkNumChannels;
    const int mid = modelInfo.midNumChannels;
    const int maxChannels = std::max({modelInfo.maxConvChannels3x3,trunk,mid,modelInfo.regularNumChannels,modelInfo.gpoolNumChannels});
    const bool fp16 = cfg.shouldUseFP16Compute;
    const bool tensor = cfg.shouldUseFP16TensorCores;
    const int mPad = cfg.getXGemmMPaddingMult(fp16,tensor);
    const int channelPad = inverse ? cfg.getXGemmNPaddingMult(fp16,tensor) : cfg.getXGemmKPaddingMult(fp16,tensor);
    const int xy = cfg.getPaddedNNXYLen(nnXLen,nnYLen,cfg.canUseFP16TensorCoresFor1x1);
    // NCHW <-> [tile area, padded channels, padded batch*tiles].
    const int spatial = batchSize * xy * maxChannels;
    const int tiled = roundUpToMultipleInt(batchSize*tilesX*tilesY,mPad) *
      roundUpToMultipleInt(maxChannels,channelPad) * tile.INTILE_XSIZE * tile.INTILE_YSIZE;
    const int inputSize = inverse ? tiled : spatial;
    const int outputSize = inverse ? spatial : tiled;
    const bool half = cfg.shouldUseFP16Storage;
    const char* seed = inverse ? "tune3x3UntransInput" : "tune3x3TransInput";
    vector<float> data;
    auto makeInput = half ? randomReadOnlyBufferHalf : randomReadOnlyBufferFloat;
    OwnedBuffer input = makeInput(seed,context,inputSize,1.0,data);
    OwnedBuffer output = half ? createReadWriteBufferHalfZeros(context,outputSize) : createReadWriteBufferFloatZeros(context,outputSize);
    auto run = inverse ? doWinogradUntransform : doWinogradTransform;
    const int channels[] = {trunk,trunk,mid,maxChannels,trunk,mid,maxChannels,trunk,mid,maxChannels};
    runSamples(accums,ret,outputSize,10,[&](int sample, double weight, float* dest) {
      cl_event event = nullptr;
      const auto err = run(kernel,commandQueue,cfg,input,output,nnXLen,nnYLen,xy,
                           batchSize,tilesX,tilesY,mPad,channels[sample],channelPad,3,&event);
      accums.countResultAndFreeEvent(err,event,weight);
      if(!accums.bad && dest != nullptr)
        blockingReadBuffer(commandQueue,output,outputSize,dest,half);
    });
    return accums;
  };
  tuneRequired(string("winograd ") + name,current,reference,std::move(configs),0.005,getDesc,test);
}



void TuneSession::tuneGPool(OpenCLTuneParams& currentConfig, const string& maybeFP16CompileOptions) const {
  out << "------------------------------------------------------" << endl;
  out << "Tuning global pooling strides" << endl;

  auto powersOfTwoUpTo = [](int n) {
    vector<int> vec;
    for(int i = 1; i <= n; i *= 2)
      vec.push_back(i);
    return vec;
  };

  int numChannels = modelInfo.gpoolNumChannels;
  using P = OpenCLParams::GPoolParams;
  auto configs = candidates(currentConfig,&OpenCLTuneParams::gPool,full,{
    {&P::XYSTRIDE, {1,2,4,8,16,32}, {1,2,4,8,16,32,64}},
    {&P::CHANNELSTRIDE, powersOfTwoUpTo(std::min(32,numChannels)), powersOfTwoUpTo(std::min(64,numChannels))},
    {&P::BATCHSTRIDE, powersOfTwoUpTo(std::min(4,batchSize))},
  });
  shuffleConfigs(configs);
  configs.insert(configs.begin(),currentConfig);

  OpenCLTuneParams referenceConfig = currentConfig;
  referenceConfig.gPool = untunedConfig.gPool;

  auto getDesc = [](const OpenCLTuneParams& cfg) { return cfg.gPool.desc(); };

  // From here set up and call kernel consistent with shapes:
  // Input shape: [batchSize, numChannels, nnYLen*nnXLen] (NCHW spatial)
  // Mask shape: [batchSize, nnYLen*nnXLen] (all 1.0 for tuning)
  // Output shape: [batchSize, 3, numChannels]
  int paddedNNXYLen = currentConfig.getPaddedNNXYLen(nnXLen, nnYLen, currentConfig.canUseFP16TensorCoresFor1x1);
  int inputNumFloats = batchSize * paddedNNXYLen * numChannels;
  int outputNumFloats = batchSize * numChannels * 3;
  auto gpoolInputVec = unitSamples("tuneGPoolInput",inputNumFloats);

  auto test = [&](const OpenCLTuneParams& cfg, vector<float>& ret, bool computeOnCPU) {
    OpenCLTuneAccums accums;

    constexpr int numToRecord = 10;
    if(computeOnCPU) {
      // GPool only varies parallelism parameters, so all configs produce identical results.
      // CPU baseline provides an independent correctness check.
      int xySize = paddedNNXYLen;
      float maskSumVal = (float)xySize;
      cpuSamples(ret,outputNumFloats,numToRecord,[&](float* retBase) {
        cpuGPool(gpoolInputVec, retBase, batchSize, numChannels, xySize, maskSumVal);
      });
      return accums;
    }

    cl_int err;
    OwnedKernel kernel = compile(
      accums,"gPoolChannelsNCHWMaskProgram","gPoolChannelsNCHWMask",
      OpenCLKernels::gPoolChannelsNCHWMask,cfg.gPool.compileOptions() + maybeFP16CompileOptions
    );
    if(!kernel)
      return accums;

    OwnedBuffer input = unitInput(context,cfg.shouldUseFP16Storage,"tuneGPoolInput",inputNumFloats);

    OwnedBuffer mask = unitMask(context,batchSize * paddedNNXYLen,cfg.shouldUseFP16Storage);
    OwnedBuffer maskSum = constantReadOnlyBufferFloat(context, batchSize, (float)(paddedNNXYLen));
    OwnedBuffer output = createReadWriteBufferFloatZeros(context, outputNumFloats);

    runSamples(accums,ret,outputNumFloats,numToRecord,[&](int, double weight, float* retBase) {
      cl_event event = nullptr;
      err = performGPoolMask(
        kernel,
        commandQueue,
        cfg,
        batchSize, numChannels, paddedNNXYLen,
        input,output,mask,maskSum,
        &event
      );

      accums.countResultAndFreeEvent(err,event,weight);
      if(accums.bad)
        return;

      if(retBase != nullptr) {
        blockingReadBuffer(commandQueue, output, outputNumFloats, retBase);
      }
    });
    return accums;
  };

  tuneRequired("global pooling",currentConfig,referenceConfig,std::move(configs),0.005,getDesc,test);
}

void TuneSession::tuneTransformerAttention(OpenCLTuneParams& currentConfig, const string& maybeFP16CompileOptions) const {
  // Skip if not a transformer model
  if(modelInfo.transformerHeadDim <= 0) {
    return;
  }

  out << "------------------------------------------------------" << endl;
  out << "Tuning transformer attention kernel" << endl;

  int headDim = modelInfo.transformerHeadDim;
  int vHeadDim = modelInfo.transformerVHeadDim;
  int numHeads = modelInfo.transformerNumHeads;
  int numKVHeads = modelInfo.transformerNumKVHeads;
  int seqLen = currentConfig.getPaddedNNXYLen(nnXLen, nnYLen, currentConfig.canUseFP16TensorCoresFor1x1);

  using P = OpenCLParams::TransformerParams;
  auto configs = candidates(currentConfig,&OpenCLTuneParams::transformer,full,{
    {&P::USE_TILED_ATTN, {0, 1}},
    {&P::ATTN_BLOCK_Q, {16, 32, 64, 128, 256}, {8, 16, 32, 64, 128, 256}},
    {&P::ATTN_BLOCK_KV, {16, 32, 64, 128}, {8, 16, 32, 64, 128}},
    {&P::Q_PER_THREAD, {1, 2, 4}, {1, 2, 4, 8}},
  });
  shuffleConfigs(configs);
  configs.insert(configs.begin(), currentConfig);

  OpenCLTuneParams referenceConfig = currentConfig;
  referenceConfig.transformer = untunedConfig.transformer;

  auto getDesc = [](const OpenCLTuneParams& cfg) { return cfg.transformer.desc(); };

  // From here set up and call kernel consistent with shapes:
  // Q shape: [batchSize*numHeads, headDim, seqLen]
  // K shape: [batchSize*numKVHeads, headDim, seqLen]
  // V shape: [batchSize*numKVHeads, vHeadDim, seqLen]
  // Mask shape: [batchSize, seqLen] (all 1.0 for tuning)
  // Output shape: [batchSize*numHeads, vHeadDim, seqLen]
  int qSize = batchSize * numHeads * headDim * seqLen;
  int kSize = batchSize * numKVHeads * headDim * seqLen;
  int vSize = batchSize * numKVHeads * vHeadDim * seqLen;
  int outSize = batchSize * numHeads * vHeadDim * seqLen;
  int maskSize = batchSize * seqLen;
  float scale = 1.0f / sqrtf((float)headDim);

  // Pre-generate random input so CPU baseline uses the same data
  vector<float> attnQVec, attnKVec, attnVVec;
  {
    auto genVec = [](const char* seed, int n, double sc, vector<float>& v) {
      Rand r(seed);
      v.resize(n);
      for(int i = 0; i < n; i++) v[i] = (float)r.nextDouble(sc);
    };
    genVec("tuneAttnQ", qSize, 1.0, attnQVec);
    genVec("tuneAttnK", kSize, 1.0, attnKVec);
    genVec("tuneAttnV", vSize, 1.0, attnVVec);
  }

  auto test = [&](const OpenCLTuneParams& cfg, vector<float>& ret, bool computeOnCPU) {
    OpenCLTuneAccums accums;

    const int numToRecord = 6;

    if(computeOnCPU) {
      cpuSamples(ret,outSize,numToRecord,[&](float* retBase) {
        cpuAttention(attnQVec, attnKVec, attnVVec, retBase, batchSize, numHeads, numKVHeads, headDim, vHeadDim, seqLen, scale);
      });
      return accums;
    }

    cl_int err;

    // Choose which kernel to compile based on USE_TILED_ATTN
    string compileOpts = maybeFP16CompileOptions;
    compileOpts += " -DATTN_HEAD_DIM=" + Global::intToString(headDim);
    compileOpts += " -DATTN_V_HEAD_DIM=" + Global::intToString(vHeadDim);
    if(cfg.transformer.USE_TILED_ATTN) {
      compileOpts += " -DATTN_BLOCK_Q=" + Global::intToString(cfg.transformer.ATTN_BLOCK_Q);
      compileOpts += " -DATTN_BLOCK_KV=" + Global::intToString(cfg.transformer.ATTN_BLOCK_KV);
      compileOpts += " -DQ_PER_THREAD=" + Global::intToString(cfg.transformer.Q_PER_THREAD);
    }

    string kernelSource = cfg.transformer.USE_TILED_ATTN
      ? OpenCLKernels::transformerScaledDotProductAttention
      : OpenCLKernels::transformerScaledDotProductAttentionNaive;
    string kernelName = cfg.transformer.USE_TILED_ATTN
      ? "scaledDotProductAttention"
      : "scaledDotProductAttentionNaive";

    OwnedKernel kernel = compile(
      accums,"tuneTransformerAttnProgram",kernelName.c_str(),
      kernelSource,compileOpts
    );
    if(!kernel)
      return accums;

    const bool fp16 = cfg.shouldUseFP16Storage;
    OwnedBuffer qBuf = unitInput(context,fp16,"tuneAttnQ",qSize);
    OwnedBuffer kBuf = unitInput(context,fp16,"tuneAttnK",kSize);
    OwnedBuffer vBuf = unitInput(context,fp16,"tuneAttnV",vSize);
    OwnedBuffer maskBuf = unitMask(context,maskSize,fp16);
    OwnedBuffer outBuf = fp16 ? createReadWriteBufferHalfZeros(context,outSize) : createReadWriteBufferFloatZeros(context,outSize);

    runSamples(accums,ret,outSize,numToRecord,[&](int, double weight, float* retBase) {
      err = setKernelArgs(kernel,qBuf,kBuf,vBuf,outBuf,maskBuf,seqLen,numHeads,numKVHeads,scale);
      if(err != CL_SUCCESS) {
        accums.bad = true;
        accums.badErr = err;
        return;
      }

      cl_event event = nullptr;
      if(cfg.transformer.USE_TILED_ATTN) {
        int blockQ = cfg.transformer.ATTN_BLOCK_Q;
        int qPerThread = cfg.transformer.Q_PER_THREAD;
        int totalQPerWG = blockQ * qPerThread;
        size_t numQGroups = ((size_t)seqLen + totalQPerWG - 1) / totalQPerWG;
        size_t globalSizes[2] = {
          numQGroups * (size_t)blockQ,
          (size_t)(batchSize * numHeads)
        };
        size_t localSizes[2] = {(size_t)blockQ, 1};
        err = enqueueKernel(commandQueue,kernel,globalSizes,localSizes,&event);
      } else {
        size_t globalSizes[2] = {
          roundUpToMultiple((size_t)seqLen, (size_t)32),
          (size_t)(batchSize * numHeads)
        };
        err = enqueueKernel(commandQueue,kernel,globalSizes,nullptr,&event);
      }

      accums.countResultAndFreeEvent(err, event, weight);
      if(accums.bad)
        return;

      if(retBase != nullptr) {
        blockingReadBuffer(commandQueue, outBuf, outSize, retBase, cfg.shouldUseFP16Storage);
      }
    });
    return accums;
  };

  tuneRequired("transformer attention",currentConfig,referenceConfig,std::move(configs),0.005,getDesc,test);
}


void TuneSession::tunePointWise(OpenCLTuneParams& currentConfig, const string& maybeFP16CompileOptions) const {
  out << "------------------------------------------------------" << endl;
  out << "Tuning pointWise (addPointWise + swiGLU)" << endl;

  bool hasSwiGLU = modelInfo.transformerFFNChannels > 0;

  using P = OpenCLParams::PointWiseParams;
  auto configs = candidates(currentConfig,&OpenCLTuneParams::pointWise,full,{
    {&P::ELTS_PER_THREAD, {1,2,4,8,16}, {1,2,4,8,16,32}},
    {&P::LOCAL_SIZE, {32,64,128,256}, {32,64,128,256,512}},
  });
  shuffleConfigs(configs);
  configs.insert(configs.begin(),currentConfig);

  OpenCLTuneParams referenceConfig = currentConfig;
  referenceConfig.pointWise = untunedConfig.pointWise;

  auto getDesc = [](const OpenCLTuneParams& cfg) { return cfg.pointWise.desc(); };

  int numChannels = modelInfo.trunkNumChannels;
  int ffnChannels = hasSwiGLU ? modelInfo.transformerFFNChannels : 0;
  int paddedNNXYLen = currentConfig.getPaddedNNXYLen(nnXLen, nnYLen, currentConfig.canUseFP16TensorCoresFor1x1);
  int addTotalSize = batchSize * numChannels * paddedNNXYLen;
  int swigluTotalSize = hasSwiGLU ? batchSize * ffnChannels * paddedNNXYLen : 0;
  // Output: addPointWise results followed by swiGLU results (if applicable)
  int addOutputNumFloats = addTotalSize;
  int swigluOutputNumFloats = swigluTotalSize;
  int combinedOutputNumFloats = addOutputNumFloats + swigluOutputNumFloats;

  auto accumInputVec = unitSamples("tunePointWiseAccum",addTotalSize);
  auto valueInputVec = unitSamples("tunePointWiseValue",addTotalSize);
  auto swigluMainVec = unitSamples("tunePointWiseSwiGLUMain",swigluTotalSize);
  auto swigluGateVec = unitSamples("tunePointWiseSwiGLUGate",swigluTotalSize);

  auto test = [&](const OpenCLTuneParams& cfg, vector<float>& ret, bool computeOnCPU) {
    OpenCLTuneAccums accums;

    constexpr int numToRecord = 10;
    if(computeOnCPU) {
      cpuSamples(ret,combinedOutputNumFloats,numToRecord,[&](float* retBase) {
        // AddPointWise reference
        for(int j = 0; j < addTotalSize; j++)
          retBase[j] = accumInputVec[j] + valueInputVec[j];
        // SwiGLU reference
        if(hasSwiGLU) {
          for(int j = 0; j < swigluTotalSize; j++) {
            float a = swigluMainVec[j];
            float b = swigluGateVec[j];
            float silu_a = a / (1.0f + expf(-a));
            retBase[addOutputNumFloats + j] = silu_a * b;
          }
        }
      });
      return accums;
    }

    cl_int err;
    string compileOptions = cfg.pointWise.compileOptions() + " " + maybeFP16CompileOptions;

    // Compile addPointWise
    OwnedKernel addKernel = compile(
      accums,"addPointWiseProgram","addPointWise",
      OpenCLKernels::addPointWise,compileOptions
    );
    if(!addKernel)
      return accums;

    // Compile swiGLU (if applicable)
    OwnedKernel swigluKernel;
    if(hasSwiGLU) {
      swigluKernel = compile(
        accums,"transformerSwiGLUProgram","transformerSwiGLU",
        OpenCLKernels::transformerSwiGLU,compileOptions
      );
      if(!swigluKernel)
        return accums;
    }

    // Create buffers
    OwnedBuffer value = unitInput(context,cfg.shouldUseFP16Storage,"tunePointWiseValue",addTotalSize);

    // CL_MEM_COPY_HOST_PTR copies the seed data. Only the device buffer must
    // be recreated for each in-place sample.
    auto halfAccum = unitSamples<half_t>("tunePointWiseAccum",cfg.shouldUseFP16Storage ? addTotalSize : 0);
    auto makeAccumBuf = [&]() {
      return cfg.shouldUseFP16Storage ? createReadWriteBuffer(context,halfAccum) : createReadWriteBuffer(context,accumInputVec);
    };

    OwnedBuffer swigluMain;
    OwnedBuffer swigluGate;
    OwnedBuffer swigluOutput;
    if(hasSwiGLU) {
      swigluMain = unitInput(context,cfg.shouldUseFP16Storage,"tunePointWiseSwiGLUMain",swigluTotalSize);
      swigluGate = unitInput(context,cfg.shouldUseFP16Storage,"tunePointWiseSwiGLUGate",swigluTotalSize);
      swigluOutput = createReadWriteBufferFloatZeros(context, swigluTotalSize);
    }

    runSamples(accums,ret,combinedOutputNumFloats,numToRecord,[&](int, double weight, float* retBase) {
      // The kernel updates the accumulation buffer in place.
      OwnedBuffer accum = makeAccumBuf();

      // Run addPointWise
      {
        cl_event event = nullptr;
        err = doAddPointWise(addKernel, commandQueue, cfg, accum, value, addTotalSize, &event);
        accums.countResultAndFreeEvent(err, event, weight);
        if(accums.bad) return;
      }

      // Run swiGLU (if applicable)
      if(hasSwiGLU) {
        cl_event event = nullptr;
        err = doSwiGLU(swigluKernel, commandQueue, cfg, swigluMain, swigluGate, swigluOutput, swigluTotalSize, &event);
        accums.countResultAndFreeEvent(err, event, weight);
        if(accums.bad) return;
      }

      if(retBase != nullptr) {
        // Record addPointWise output
        if(cfg.shouldUseFP16Storage)
          blockingReadBufferHalfToFloat(commandQueue, accum, addOutputNumFloats, retBase);
        else
          blockingReadBuffer(commandQueue, accum, addOutputNumFloats, retBase);
        // Record swiGLU output
        if(hasSwiGLU) {
          if(cfg.shouldUseFP16Storage)
            blockingReadBufferHalfToFloat(commandQueue, swigluOutput, swigluOutputNumFloats, retBase + addOutputNumFloats);
          else
            blockingReadBuffer(commandQueue, swigluOutput, swigluOutputNumFloats, retBase + addOutputNumFloats);
        }
      }
    });
    return accums;
  };

  tuneRequired("pointWise",currentConfig,referenceConfig,std::move(configs),0.05,getDesc,test);
}

void TuneSession::tuneAddChannelBiasesNCHW(OpenCLTuneParams& currentConfig, const string& maybeFP16CompileOptions) const {
  out << "------------------------------------------------------" << endl;
  out << "Tuning addChannelBiasesNCHW" << endl;

  using P = OpenCLParams::AddChannelBiasesNCHWParams;
  auto configs = candidates(currentConfig,&OpenCLTuneParams::addChannelBiasesNCHW,full,{
    {&P::XY_ELTS_PER_THREAD, {1,2,4}},
    {&P::NC_ELTS_PER_THREAD, {1,2,4,8}},
  });
  shuffleConfigs(configs);
  configs.insert(configs.begin(),currentConfig);

  OpenCLTuneParams referenceConfig = currentConfig;
  referenceConfig.addChannelBiasesNCHW = untunedConfig.addChannelBiasesNCHW;

  auto getDesc = [](const OpenCLTuneParams& cfg) { return cfg.addChannelBiasesNCHW.desc(); };

  int numChannels = modelInfo.trunkNumChannels;
  int nnXYLen = currentConfig.getPaddedNNXYLen(nnXLen, nnYLen, currentConfig.canUseFP16TensorCoresFor1x1);
  int ncSize = batchSize * numChannels;
  int accumSize = ncSize * nnXYLen;
  int outputNumFloats = accumSize;
  auto accumInputVec = unitSamples("tuneAddChannelBiasesAccum",accumSize);
  auto biasInputVec = unitSamples("tuneAddChannelBiasesBias",ncSize);

  auto test = [&](const OpenCLTuneParams& cfg, vector<float>& ret, bool computeOnCPU) {
    OpenCLTuneAccums accums;

    constexpr int numToRecord = 10;
    if(computeOnCPU) {
      cpuSamples(ret,outputNumFloats,numToRecord,[&](float* retBase) {
        for(int nc = 0; nc < ncSize; nc++) {
          for(int xy = 0; xy < nnXYLen; xy++) {
            retBase[nc * nnXYLen + xy] = accumInputVec[nc * nnXYLen + xy] + biasInputVec[nc];
          }
        }
      });
      return accums;
    }

    cl_int err;
    OwnedKernel kernel = compile(
      accums,"addChannelBiasesNCHWProgram","addChannelBiasesNCHW",
      OpenCLKernels::addChannelBiasesNCHW,cfg.addChannelBiasesNCHW.compileOptions() + " " + maybeFP16CompileOptions
    );
    if(!kernel)
      return accums;

    // accum needs to be read-write since the kernel modifies it in-place
    // CL_MEM_COPY_HOST_PTR copies the seed data. Only the device buffer must
    // be recreated for each in-place sample.
    auto halfAccum = unitSamples<half_t>("tuneAddChannelBiasesAccum",cfg.shouldUseFP16Storage ? accumSize : 0);
    auto makeAccumBuf = [&]() {
      return cfg.shouldUseFP16Storage ? createReadWriteBuffer(context,halfAccum) : createReadWriteBuffer(context,accumInputVec);
    };

    OwnedBuffer bias = createReadOnlyBuffer(context, biasInputVec);

    runSamples(accums,ret,outputNumFloats,numToRecord,[&](int, double weight, float* retBase) {
      // The kernel updates the accumulation buffer in place.
      OwnedBuffer accum = makeAccumBuf();

      // Dispatch using same logic as openclbackend.cpp addChannelBiases
      int xyEltsPerThread = cfg.addChannelBiasesNCHW.XY_ELTS_PER_THREAD;
      int ncEltsPerThread = cfg.addChannelBiasesNCHW.NC_ELTS_PER_THREAD;
      size_t xyThreads = ((size_t)nnXYLen + xyEltsPerThread - 1) / xyEltsPerThread;
      size_t ncThreads = ((size_t)ncSize + ncEltsPerThread - 1) / ncEltsPerThread;
      size_t globalSizes[2] = {roundUpToMultiple(xyThreads, (size_t)32), ncThreads};
      size_t localSizes[2] = {32, 1};

      err = setKernelArgs(kernel,accum,bias,ncSize,nnXYLen);
      if(err != CL_SUCCESS) {
        accums.bad = true;
        accums.badErr = err;
        return;
      }

      cl_event event = nullptr;
      err = enqueueKernel(commandQueue,kernel,globalSizes,localSizes,&event);

      accums.countResultAndFreeEvent(err,event,weight);
      if(accums.bad)
        return;

      if(retBase != nullptr) {
        if(cfg.shouldUseFP16Storage)
          blockingReadBufferHalfToFloat(commandQueue, accum, outputNumFloats, retBase);
        else
          blockingReadBuffer(commandQueue, accum, outputNumFloats, retBase);
      }
    });
    return accums;
  };

  tuneRequired("addChannelBiasesNCHW",currentConfig,referenceConfig,std::move(configs),0.005,getDesc,test);
}

void TuneSession::tuneTransformerRMSNorm(OpenCLTuneParams& currentConfig, const string& maybeFP16CompileOptions) const {
  // Skip if not a transformer model
  if(modelInfo.transformerHeadDim <= 0) {
    return;
  }

  out << "------------------------------------------------------" << endl;
  out << "Tuning transformerRMSNorm" << endl;

  using P = OpenCLParams::TransformerRMSNormParams;
  auto configs = candidates(currentConfig,&OpenCLTuneParams::transformerRMSNorm,full,{
    {&P::WG_C_SIZE, {32,64,128,256}, {32,64,128,256,512}},
    {&P::WG_XY_SIZE, {1,2,4,8,16}, {1,2,4,8,16,32}},
    {&P::C_PER_THREAD, {1,2,4,8}, {1,2,4,8,16}},
  });
  shuffleConfigs(configs);
  configs.insert(configs.begin(),currentConfig);

  OpenCLTuneParams referenceConfig = currentConfig;
  referenceConfig.transformerRMSNorm = untunedConfig.transformerRMSNorm;

  auto getDesc = [](const OpenCLTuneParams& cfg) { return cfg.transformerRMSNorm.desc(); };

  int numChannels = modelInfo.trunkNumChannels;
  int paddedNNXYLen = currentConfig.getPaddedNNXYLen(nnXLen, nnYLen, currentConfig.canUseFP16TensorCoresFor1x1);
  int inputNumFloats = batchSize * numChannels * paddedNNXYLen;
  int outputNumFloats = inputNumFloats;

  auto inputVec = unitSamples("tuneTransformerRMSNormInput",inputNumFloats);
  auto weightVec = unitSamples("tuneTransformerRMSNormWeight",numChannels);

  auto test = [&](const OpenCLTuneParams& cfg, vector<float>& ret, bool computeOnCPU) {
    OpenCLTuneAccums accums;

    int xySize = paddedNNXYLen;

    constexpr int numToRecord = 10;
    if(computeOnCPU) {
      cpuSamples(ret,outputNumFloats,numToRecord,[&](float* retBase) {
        for(int n = 0; n < batchSize; n++) {
          for(int xy = 0; xy < xySize; xy++) {
            // mask is 1.0
            float sumSq = 0.0f;
            for(int c = 0; c < numChannels; c++) {
              float val = inputVec[(n * numChannels + c) * xySize + xy];
              sumSq += val * val;
            }
            float rms = 1.0f / sqrtf(sumSq / (float)numChannels + 1e-6f);
            for(int c = 0; c < numChannels; c++) {
              float val = inputVec[(n * numChannels + c) * xySize + xy];
              // Matches kernel: (val * rms * gamma + beta) * mask, with beta = 0 and maskVal = 1.0
              retBase[(n * numChannels + c) * xySize + xy] = (val * rms * weightVec[c] + 0.0f);
            }
          }
        }
      });
      return accums;
    }

    cl_int err;
    OwnedKernel kernel = compile(
      accums,"tuneTransformerRMSNormProgram","transformerRMSNorm",
      OpenCLKernels::transformerRMSNorm,cfg.transformerRMSNorm.compileOptions() + " " + maybeFP16CompileOptions
    );
    if(!kernel)
      return accums;

    OwnedBuffer input = unitInput(context,cfg.shouldUseFP16Storage,"tuneTransformerRMSNormInput",inputNumFloats);

    OwnedBuffer mask = unitMask(context,batchSize * paddedNNXYLen,cfg.shouldUseFP16Storage);
    OwnedBuffer weight = createReadOnlyBuffer(context, weightVec);
    // The shared transformerRMSNorm kernel takes a per-channel beta (bias); this norm has none, so pass zeros.
    vector<float> zeroBetaVec(numChannels, 0.0f);
    OwnedBuffer beta = createReadOnlyBuffer(context, zeroBetaVec);
    OwnedBuffer output = createReadWriteBufferFloatZeros(context, outputNumFloats);

    int wgCSize = cfg.transformerRMSNorm.WG_C_SIZE;
    int wgXYSize = cfg.transformerRMSNorm.WG_XY_SIZE;
    int numXYGroups = (xySize + wgXYSize - 1) / wgXYSize;

    runSamples(accums,ret,outputNumFloats,numToRecord,[&](int, double weight2, float* retBase) {
      float tunerEpsilon2 = 1e-6f;
      // Arg order must match the transformerRMSNorm kernel signature:
      // input, output, weight(gamma), beta, mask, nSize, cSize, xySize, epsilon
      err = setKernelArgs(kernel,input,output,weight,beta,mask,batchSize,numChannels,paddedNNXYLen,tunerEpsilon2);
      if(err != CL_SUCCESS) {
        accums.bad = true;
        accums.badErr = err;
        return;
      }

      size_t globalSizes[2] = {(size_t)(wgCSize * wgXYSize) * (size_t)numXYGroups, (size_t)batchSize};
      size_t localSizes[2] = {(size_t)(wgCSize * wgXYSize), 1};
      cl_event event = nullptr;
      err = enqueueKernel(commandQueue,kernel,globalSizes,localSizes,&event);

      accums.countResultAndFreeEvent(err, event, weight2);
      if(accums.bad)
        return;

      if(retBase != nullptr) {
        if(cfg.shouldUseFP16Storage)
          blockingReadBufferHalfToFloat(commandQueue, output, outputNumFloats, retBase);
        else
          blockingReadBuffer(commandQueue, output, outputNumFloats, retBase);
      }
    });
    return accums;
  };

  tuneRequired("transformerRMSNorm",currentConfig,referenceConfig,std::move(configs),0.05,getDesc,test);
}

void TuneSession::tuneSpatialRMSNorm(OpenCLTuneParams& currentConfig, const string& maybeFP16CompileOptions) const {
  out << "------------------------------------------------------" << endl;
  out << "Tuning spatialRMSNorm" << endl;

  using P = OpenCLParams::SpatialRMSNormParams;
  auto configs = candidates(currentConfig,&OpenCLTuneParams::spatialRMSNorm,full,{
    {&P::TILE_SIZE, {32,64,128,256,512}, {32,64,128,256,512,1024}},
    {&P::APPLY_ELTS_PER_THREAD, {1,2,4,8,16}, {1,2,4,8,16,32}},
  });
  shuffleConfigs(configs);
  configs.insert(configs.begin(),currentConfig);

  OpenCLTuneParams referenceConfig = currentConfig;
  referenceConfig.spatialRMSNorm = untunedConfig.spatialRMSNorm;

  auto getDesc = [](const OpenCLTuneParams& cfg) { return cfg.spatialRMSNorm.desc(); };

  int numChannels = modelInfo.trunkNumChannels;
  int paddedNNXYLen = currentConfig.getPaddedNNXYLen(nnXLen, nnYLen, currentConfig.canUseFP16TensorCoresFor1x1);
  int inputNumFloats = batchSize * numChannels * paddedNNXYLen;
  int outputNumFloats = inputNumFloats;

  auto inputVec = unitSamples("tuneSpatialRMSNormInput",inputNumFloats);
  auto gammaVec = unitSamples("tuneSpatialRMSNormGamma",numChannels);
  auto betaVec = unitSamples("tuneSpatialRMSNormBeta",numChannels);

  auto test = [&](const OpenCLTuneParams& cfg, vector<float>& ret, bool computeOnCPU) {
    OpenCLTuneAccums accums;

    int xySize = paddedNNXYLen;
    float maskSumVal = (float)xySize;

    constexpr int numToRecord = 10;
    if(computeOnCPU) {
      cpuSamples(ret,outputNumFloats,numToRecord,[&](float* retBase) {
        for(int n = 0; n < batchSize; n++) {
          // Compute sum of squares across all channels and spatial positions
          float sumSq = 0.0f;
          for(int c = 0; c < numChannels; c++) {
            for(int xy = 0; xy < xySize; xy++) {
              float val = inputVec[(n * numChannels + c) * xySize + xy]; // mask is 1.0
              sumSq += val * val;
            }
          }
          float denom = maskSumVal * (float)numChannels;
          float rms = 1.0f / sqrtf(sumSq / denom + 1e-6f);
          // Apply normalization
          for(int c = 0; c < numChannels; c++) {
            for(int xy = 0; xy < xySize; xy++) {
              float val = inputVec[(n * numChannels + c) * xySize + xy];
              float result = val * rms * gammaVec[c] + betaVec[c]; // mask is 1.0
              retBase[(n * numChannels + c) * xySize + xy] = result;
            }
          }
        }
      });
      return accums;
    }

    cl_int err;

    // Compile all 3 kernels

    string reduceOptions = cfg.spatialRMSNorm.reduceCompileOptions();

    OwnedKernel sumSqKernel = compile(
      accums,"transformerSpatialRMSNormSumSqProgram","transformerSpatialRMSNormSumSq",
      OpenCLKernels::transformerSpatialRMSNormSumSq,reduceOptions + " " + maybeFP16CompileOptions
    );
    if(!sumSqKernel)
      return accums;

    OwnedKernel reduceKernel = compile(
      accums,"transformerSpatialRMSNormReduceProgram","transformerSpatialRMSNormReduce",
      OpenCLKernels::transformerSpatialRMSNormReduce,reduceOptions
    );
    if(!reduceKernel)
      return accums;

    OwnedKernel applyKernel = compile(
      accums,"transformerSpatialRMSNormApplyProgram","transformerSpatialRMSNormApply",
      OpenCLKernels::transformerSpatialRMSNormApply,cfg.spatialRMSNorm.applyCompileOptions() + " " + maybeFP16CompileOptions
    );
    if(!applyKernel)
      return accums;

    // Compute sizing
    int tileSize = cfg.spatialRMSNorm.TILE_SIZE;
    int chwSize = numChannels * xySize;
    OpenCLHelpers::SpatialRMSNormSizing sizing = OpenCLHelpers::computeSpatialRMSNormSizing(tileSize, chwSize);

    // Create buffers
    OwnedBuffer input = unitInput(context,cfg.shouldUseFP16Storage,"tuneSpatialRMSNormInput",inputNumFloats);

    OwnedBuffer mask = unitMask(context,batchSize * paddedNNXYLen,cfg.shouldUseFP16Storage);
    OwnedBuffer maskSum = constantReadOnlyBufferFloat(context, batchSize, (float)paddedNNXYLen);
    OwnedBuffer gamma = createReadOnlyBuffer(context, gammaVec);
    OwnedBuffer beta = createReadOnlyBuffer(context, betaVec);
    OwnedBuffer partialSumsBuf = createReadWriteBufferFloatZeros(context, batchSize * sizing.numCHWWorkgroups);
    OwnedBuffer finalSumBuf = createReadWriteBufferFloatZeros(context, batchSize);
    OwnedBuffer output = createReadWriteBufferFloatZeros(context, outputNumFloats);

    runSamples(accums,ret,outputNumFloats,numToRecord,[&](int, double weight, float* retBase) {
      // Kernel 1: SumSq (pass 1 reduction)
      err = OpenCLHelpers::doSpatialRMSNormSumSq(
        sumSqKernel, commandQueue,
        batchSize, numChannels, xySize,
        tileSize, sizing.tilesPerGroupPass1, sizing.numCHWWorkgroups,
        input, mask, partialSumsBuf, NULL
      );
      if(err != 0) { accums.bad = true; accums.badErr = err; return; }

      // Kernel 2: Reduce (pass 2 reduction)
      err = OpenCLHelpers::doSpatialRMSNormReduce(
        reduceKernel, commandQueue,
        batchSize, sizing.numCHWWorkgroups,
        tileSize, sizing.tilesPerGroupPass2,
        partialSumsBuf, finalSumBuf, NULL
      );
      if(err != 0) { accums.bad = true; accums.badErr = err; return; }

      // Kernel 3: Apply
      cl_event event = nullptr;
      float tunerEpsilon = 1e-6f;
      err = OpenCLHelpers::doSpatialRMSNormApply(
        applyKernel, commandQueue,
        cfg,
        batchSize, numChannels, xySize,
        tunerEpsilon,
        input, output, gamma, beta,
        mask, maskSum, finalSumBuf, &event
      );

      accums.countResultAndFreeEvent(err, event, weight);
      if(accums.bad)
        return;

      if(retBase != nullptr) {
        if(cfg.shouldUseFP16Storage)
          blockingReadBufferHalfToFloat(commandQueue, output, outputNumFloats, retBase);
        else
          blockingReadBuffer(commandQueue, output, outputNumFloats, retBase);
      }
    });
    return accums;
  };

  tuneRequired("spatialRMSNorm",currentConfig,referenceConfig,std::move(configs),0.05,getDesc,test);
}

static void dummyThreadLoop(
  const vector<DeviceInfo>& allDeviceInfos,
  Logger* logger,
  int gpuIdxForTuning,
  WaitableFlag& dummyInitializedOrDeadFlag,
  WaitableFlag& dummyShouldStopFlag
) {
  auto reportFailure = [&](const string& message) {
    // If we can't compile the kernel for the dummy thread, then just quit.
    if(logger) {
      logger->write("WARNING: Dummy thread to load the GPU while tuning failed");
      logger->write(message);
    }
    if(logger == NULL || (!logger->isLoggingToStdout() && !logger->isLoggingToStderr())) {
      cerr << "WARNING: Dummy thread to load the GPU while tuning failed" << endl;
      cerr << message << endl;
    }
  };
  if(logger) {
    logger->write("Dummy tuning thread starting");
  }

  const bool enableProfiling = false;
  DevicesContext devicesContext(allDeviceInfos, {gpuIdxForTuning}, logger, enableProfiling);

  const InitializedDevice* device = devicesContext.findGpuExn(gpuIdxForTuning);
  const cl_context& context = device->context;
  cl_command_queue commandQueue = device->commandQueue;
  const vector<cl_device_id>& deviceIdsToUse = { device->info.deviceId };

  OpenCLTuneParams cfg;
  cfg.xGemmDirect.MDIMCD = 8;
  cfg.xGemmDirect.NDIMCD = 8;
  cfg.xGemmDirect.MDIMAD = 8;
  cfg.xGemmDirect.NDIMBD = 8;

  cl_int err;
  string compileError;
  bool compileSuc;

  cl_program xGemmProgram;
  compileSuc = tryCompileProgram(
    "xgemmDirectProgram", context, deviceIdsToUse, OpenCLKernels::xgemmDirect,
    cfg.xGemmDirect.compileOptions() + " -DROUTINE_GEMMSTRIDEDBATCHED",
    xGemmProgram, compileError
  );
  if(!compileSuc) {
    reportFailure("Compile error: " + compileError);
    dummyInitializedOrDeadFlag.setPermanently(true);
    return;
  }

  cl_program addPointWiseProgram;
  compileSuc = tryCompileProgram(
    "addPointWiseProgram", context, deviceIdsToUse, OpenCLKernels::addPointWise,
    string(), addPointWiseProgram, compileError
  );
  if(!compileSuc) {
    reportFailure("Compile error: " + compileError);
    dummyInitializedOrDeadFlag.setPermanently(true);
    return;
  }

  cl_kernel xGemmKernel = clCreateKernel(xGemmProgram, "XgemmDirectStridedBatchedNN", &err);
  if(err != 0) {
    reportFailure("createKernel error code " + Global::intToString(err));
    dummyInitializedOrDeadFlag.setPermanently(true);
    return;
  }
  cl_kernel addPointWiseKernel = clCreateKernel(addPointWiseProgram, "addPointWise", &err);
  if(err != 0) {
    reportFailure("createKernel error code " + Global::intToString(err));
    dummyInitializedOrDeadFlag.setPermanently(true);
    return;
  }

  const int batchSize = 1;
  const int mSize = 97;
  const int kSize = 151;

  vector<float> matrixAVec;
  vector<float> matrixBVec;
  vector<float> matrixCVec;
  vector<float> matrixDVec;
  cl_mem matrixA = randomReadOnlyBufferFloat("dummyThreadA", context, kSize*kSize, 1.2 / kSize, matrixAVec);
  cl_mem matrixB = randomReadOnlyBufferFloat("dummyThreadB", context, kSize*kSize, 1.2 / kSize, matrixBVec);
  cl_mem matrixC = randomReadOnlyBufferFloat("dummyThreadC", context, mSize*kSize, 1.0, matrixCVec);
  cl_mem matrixD = randomReadOnlyBufferFloat("dummyThreadD", context, mSize*kSize, 1.0, matrixDVec);
  cl_mem buffer = createReadWriteBufferFloatZeros(context, mSize*kSize);
  cl_mem buffer2 = createReadWriteBufferFloatZeros(context, mSize*kSize);

  vector<float> output(mSize*kSize, 0.0f);

  // Batch size 1, so no strides
  int aStride = 0;
  int bStride = 0;
  int cStride = 0;

  Rand rand("dummyThreadLoop");
  dummyInitializedOrDeadFlag.setPermanently(true);

  double total = 0.0;
  bool first = true;
  while(!dummyShouldStopFlag.get()) {
    int which = rand.nextInt(0,6);
    if(first) {
      which = 4;
      first = false;
    }
    if(which == 0 || which == 1 || which == 2 || which == 3) {
      cl_event event;
      err = doStridedBatchedXGemmDirect_KM_KN_NM(
        xGemmKernel,
        commandQueue,
        cfg,
        mSize, kSize, kSize,
        aStride, bStride, cStride,
        buffer, ((which == 0 || which == 1) ? matrixA : matrixB), buffer2,
        batchSize,
        &event
      );

      if(err != 0) {
        reportFailure("doStridedBatchedXGemmDirect_KM_KN_NM error code " + Global::intToString(err));
        return;
      }
      err = clWaitForEvents(1, &event);
      //If the kernel does bad things the error might also pop up here
      if(err != 0) {
        reportFailure("doStridedBatchedXGemmDirect_KM_KN_NM error code " + Global::intToString(err));
        return;
      }

      clReleaseEvent(event);
      std::swap(buffer,buffer2);
    }
    else if(which == 4 || which == 5) {
      cl_event event;
      OpenCLTuneParams defaultParams;
      err = OpenCLHelpers::doAddPointWise(
        addPointWiseKernel, commandQueue, defaultParams, buffer, (which == 4 ? matrixC : matrixD), mSize*kSize, &event
      );

      if(err != 0) {
        reportFailure("doStridedBatchedXGemmDirect_KM_KN_NM error code " + Global::intToString(err));
        return;
      }
      err = clWaitForEvents(1, &event);
      //If the kernel does bad things the error might also pop up here
      if(err != 0) {
        reportFailure("doStridedBatchedXGemmDirect_KM_KN_NM error code " + Global::intToString(err));
        return;
      }
      clReleaseEvent(event);
    }
    else {
      blockingReadBuffer(commandQueue, buffer, mSize*kSize, output.data());
      float subTotal = 0.0f;
      for(int i = 0; i<mSize*kSize; i++)
        subTotal += output[i];
      total += (double)subTotal;
    }
  }
  (void)total;
  if(logger != NULL)
    logger->write("Tuning dummy thread numeric total: " + Global::doubleToString(total));


  clReleaseMemObject(matrixA);
  clReleaseMemObject(matrixB);
  clReleaseMemObject(matrixC);
  clReleaseMemObject(matrixD);
  clReleaseMemObject(buffer);
  clReleaseMemObject(buffer2);

  clReleaseKernel(addPointWiseKernel);
  clReleaseKernel(xGemmKernel);
  clReleaseProgram(addPointWiseProgram);
  clReleaseProgram(xGemmProgram);

  return;
}



void OpenCLTuner::tune(
  const OpenCLTuneParams& initialConfig,
  const vector<DeviceInfo>& allDeviceInfos,
  DevicesContext& devicesContext,
  int gpuIdx,
  int batchSize,
  int nnXLen,
  int nnYLen,
  enabled_t testFP16Mode,
  enabled_t testFP16StorageMode,
  enabled_t testFP16ComputeMode,
  enabled_t testFP16TensorCoresMode,
  OpenCLTuner::ModelInfoForTuning modelInfo,
  bool full,
  int winograd3x3TileSize,
  Logger* logger,
  ostream& out,
  bool verboseErrors,
  bool verboseTuner,
  OpenCLTuneParams& tunedConfig
) {
  const InitializedDevice* device = devicesContext.findGpuExn(gpuIdx);
  const cl_context& context = device->context;
  cl_command_queue commandQueue = device->commandQueue;
  const vector<cl_device_id>& deviceIdsToUse = { device->info.deviceId };

  out << "Beginning GPU tuning for " << device->info.name << " modelVersion " << modelInfo.modelVersion << " channels " << modelInfo.trunkNumChannels << endl;

  // Start a dummy thread to put a bunch of load on the GPU, so that we can encourage dynamic-clock-speed GPUs
  // to stay at a high setting during the tuning.
  WaitableFlag dummyInitializedOrDeadFlag;
  WaitableFlag dummyShouldStopFlag;
  std::thread dummyThread(
    dummyThreadLoop,
    std::ref(allDeviceInfos),
    logger,
    gpuIdx,
    std::ref(dummyInitializedOrDeadFlag),
    std::ref(dummyShouldStopFlag)
  );
  dummyInitializedOrDeadFlag.waitUntilTrue();
  // Stops and joins the dummy thread on every exit path. A tuning error throws out of this function,
  // and destroying a still-joinable std::thread would terminate the process instead of reporting it.
  struct DummyThreadStopper {
    WaitableFlag& shouldStop;
    std::thread& thread;
    ~DummyThreadStopper() {
      shouldStop.setPermanently(true);
      if(thread.joinable())
        thread.join();
    }
  } dummyThreadStopper{dummyShouldStopFlag, dummyThread};

  OpenCLTuneParams untunedConfig = OpenCLTuneParams();
  OpenCLTuneParams currentConfig = initialConfig;

  if(winograd3x3TileSize == 2 || winograd3x3TileSize == 4) {
    out << "Setting winograd3x3TileSize = " << winograd3x3TileSize << endl;
    for(auto* tile: {&untunedConfig.conv3x3,&currentConfig.conv3x3}) {
      tile->INTILE_XSIZE = tile->INTILE_YSIZE = winograd3x3TileSize + 2;
      tile->OUTTILE_XSIZE = tile->OUTTILE_YSIZE = winograd3x3TileSize;
    }
  }

  if(!currentConfig.isValid()) {
    out << "Loaded a config but the config was invalid, starting tuning from basic config" << endl;
    currentConfig = untunedConfig;
  }

  const TuneSession session{
    untunedConfig,context,commandQueue,deviceIdsToUse,batchSize,nnXLen,nnYLen,modelInfo,full,out,verboseErrors,verboseTuner
  };
  double bestXGemmDirectKernelsPerSecond = 0.0;
  {
    OpenCLTuneParams result;
    session.tuneXGemmDirect(currentConfig,result,bestXGemmDirectKernelsPerSecond);
    currentConfig = result;
  }

  {
    OpenCLTuneParams result;
    double bestKernelsPerSecond = 0.0;
    session.tuneXGemm(currentConfig,/*useFP16Storage=*/false,result,bestKernelsPerSecond);
    currentConfig = result;

    //Start with having nothing enabled by default
    currentConfig.canUseFP16Storage = false;
    currentConfig.canUseFP16Compute = false;
    currentConfig.canUseFP16TensorCores = false;
    currentConfig.canUseFP16TensorCoresFor1x1 = false;
    currentConfig.shouldUseFP16Storage = false;
    currentConfig.shouldUseFP16Compute = false;
    currentConfig.shouldUseFP16TensorCores = false;
    currentConfig.shouldUseFP16TensorCoresFor1x1 = false;
    //Initialize xGemm16 config to the best non-fp16 config, by default
    currentConfig.xGemm16 = currentConfig.xGemm;

    bool shouldTestFP16 = testFP16Mode != enabled_t::False;
    //Try FP16 if allowed
    if(!shouldTestFP16) {
      out << "Not enabling FP16 for anything since FP16 disabled" << endl;
    }
    else {
      const double bestKernelsPerSecondFP32Only = bestKernelsPerSecond;

      //Since FP16 loses precision, require that it be faster by at least this much to use it
      static constexpr double FP16_REQUIRED_SPEEDUP = 1.2;
      //Tensor cores actually sometimes seem to perform better in practice than the tuning indicates
      static constexpr double FP16_TENSORCORE_REQUIRED_SPEEDUP = 0.9;
      bool foundGoodFP16 = false;

      //The tensor core kernels are NVIDIA PTX inline assembly, so no other vendor's compiler can build them.
      //Some compilers crash the whole process on them instead of reporting a build failure.
      bool shouldTestFP16TensorCores = testFP16TensorCoresMode == enabled_t::True || (testFP16TensorCoresMode == enabled_t::Auto && !foundGoodFP16 && device->info.isNvidia);
      if(testFP16TensorCoresMode == enabled_t::Auto && !device->info.isNvidia)
        out << "Skipping FP16 tensor core tuning since this is not an NVIDIA device" << endl;
      if(shouldTestFP16TensorCores) {
        {
          OpenCLTuneParams result16;
          double bestKernelsPerSecond16 = 0.0;
          bool suc = session.tuneHGemmWmma(currentConfig,result16,bestKernelsPerSecond16);
          if(!suc) {
            out << "FP16 tensor core tuning failed, assuming no FP16 tensor core support" << endl;
          }
          else if(bestKernelsPerSecond16 / FP16_TENSORCORE_REQUIRED_SPEEDUP < bestKernelsPerSecond) {
            currentConfig = result16;
            currentConfig.canUseFP16Storage = true;
            currentConfig.canUseFP16TensorCores = true;
            out << "FP16 tensor cores not significantly faster, not enabling" << endl;
          }
          else {
            currentConfig = result16;
            currentConfig.canUseFP16Storage = true;
            currentConfig.canUseFP16TensorCores = true;
            currentConfig.shouldUseFP16Storage = true;
            currentConfig.shouldUseFP16TensorCores = true;
            bestKernelsPerSecond = bestKernelsPerSecond16 / FP16_TENSORCORE_REQUIRED_SPEEDUP;
            foundGoodFP16 = true;
            out << "Enabling FP16 tensor cores due to better performance" << endl;
          }
        }
        {
          // Also try tuning FP16 tensor cores for 1x1 convs
          OpenCLTuneParams result16;
          double bestKernelsPerSecond16 = 0.0;
          bool suc = session.tuneHGemmWmmaNCHW(currentConfig,result16,bestKernelsPerSecond16);
          if(!suc) {
            out << "FP16 tensor core tuning failed for 1x1 convs" << endl;
            currentConfig.canUseFP16TensorCoresFor1x1 = false;
            currentConfig.shouldUseFP16TensorCoresFor1x1 = false;
          }
          // If we're using tensor cores normally, AND they're fast enough, then use them for 1x1 convs.
          // Require a 20% speedup to be conservative: using tensor cores for 1x1 convs pads every
          // spatial plane to a multiple of 16 or of MWARP, whichever is larger, so all other spatial
          // kernels also run on the padded length, a cost that this GEMM-only timing does not include.
          else if(currentConfig.shouldUseFP16TensorCores && bestKernelsPerSecond16 / 1.2 >= bestXGemmDirectKernelsPerSecond) {
            out << "FP16 tensor cores enabled for 1x1 convs" << endl;
            currentConfig = result16;
            currentConfig.canUseFP16TensorCoresFor1x1 = true;
            currentConfig.shouldUseFP16TensorCoresFor1x1 = true;
          }
          else {
            out << "FP16 tensor cores not enabled for 1x1 convs" << endl;
            currentConfig = result16;
            currentConfig.canUseFP16TensorCoresFor1x1 = true;
            currentConfig.shouldUseFP16TensorCoresFor1x1 = false;
          }
        }
      }

      bool shouldTestFP16Compute = testFP16ComputeMode == enabled_t::True || (testFP16ComputeMode == enabled_t::Auto && device->info.supportsFP16Compute);
      if(shouldTestFP16Compute) {
        OpenCLTuneParams result16;
        double bestKernelsPerSecond16 = 0.0;
        bool suc = session.tuneXGemm16(currentConfig,result16,bestKernelsPerSecond16);

        if(!suc) {
          out << "FP16 compute tuning failed, assuming no FP16 compute support" << endl;
          currentConfig.xGemm16 = currentConfig.xGemm;
        }
        else if(bestKernelsPerSecond16 / FP16_REQUIRED_SPEEDUP < bestKernelsPerSecondFP32Only) {
          currentConfig = result16;
          currentConfig.canUseFP16Compute = true;
          out << "FP16 compute not significantly faster, not enabling" << endl;
        }
        else if(bestKernelsPerSecond16 / FP16_REQUIRED_SPEEDUP < bestKernelsPerSecond) {
          currentConfig = result16;
          currentConfig.canUseFP16Compute = true;
          currentConfig.shouldUseFP16Compute = true;
          out << "FP16 compute not significantly faster than tensor cores, using it generally but using tensor cores for convs" << endl;
        }
        else {
          currentConfig = result16;
          currentConfig.canUseFP16Compute = true;
          currentConfig.canUseFP16Storage = true;
          currentConfig.shouldUseFP16Storage = true;
          currentConfig.shouldUseFP16Compute = true;
          currentConfig.shouldUseFP16TensorCores = false;
          currentConfig.shouldUseFP16TensorCoresFor1x1 = false;
          bestKernelsPerSecond = bestKernelsPerSecond16 / FP16_REQUIRED_SPEEDUP;
          foundGoodFP16 = true;
          out << "Enabling FP16 compute due to better performance" << endl;
        }
      }

      if(testFP16StorageMode == enabled_t::True || (testFP16StorageMode == enabled_t::Auto && !foundGoodFP16)) {
        OpenCLTuneParams result16;
        double bestKernelsPerSecond16 = 0.0;
        bool suc = session.tuneXGemm(currentConfig,/*useFP16Storage16=*/true,result16,bestKernelsPerSecond16);

        if(!suc) {
          out << "FP16 storage tuning failed, assuming no FP16 storage support" << endl;
        }
        else if(bestKernelsPerSecond16 / FP16_REQUIRED_SPEEDUP < bestKernelsPerSecond) {
          currentConfig.canUseFP16Storage = true;
          out << "FP16 storage not significantly faster, not enabling on its own" << endl;
        }
        else {
          currentConfig = result16;
          currentConfig.canUseFP16Storage = true;
          currentConfig.shouldUseFP16Storage = true;
          currentConfig.shouldUseFP16Compute = false;
          currentConfig.shouldUseFP16TensorCores = false;
          currentConfig.shouldUseFP16TensorCoresFor1x1 = false;
          bestKernelsPerSecond = bestKernelsPerSecond16 / FP16_REQUIRED_SPEEDUP;
          foundGoodFP16 = true;
          out << "Enabling FP16 storage due to better performance" << endl;
        }
      }
    }
  }

  out << "------------------------------------------------------" << endl;
  string maybeFP16CompileOptions;
  if(currentConfig.shouldUseFP16Storage) {
    out << "Using FP16 storage!" << endl;
    maybeFP16CompileOptions += OpenCLKernels::fp16StorageDefine;
  }
  else {
    out << "Using FP32 storage!" << endl;
  }
  if(currentConfig.shouldUseFP16Compute) {
    out << "Using FP16 compute!" << endl;
    maybeFP16CompileOptions += OpenCLKernels::fp16ComputeDefine;
  }
  else {
    out << "Using FP32 compute!" << endl;
  }
  if(currentConfig.shouldUseFP16TensorCores) {
    out << "Using FP16 tensor cores!" << endl;
  }


  session.tuneTransform(currentConfig,maybeFP16CompileOptions);
  session.tuneUntransform(currentConfig,maybeFP16CompileOptions);
  session.tuneGPool(currentConfig,maybeFP16CompileOptions);
  session.tuneTransformerAttention(currentConfig,maybeFP16CompileOptions);
  session.tuneTransformerRMSNorm(currentConfig,maybeFP16CompileOptions);
  session.tunePointWise(currentConfig,maybeFP16CompileOptions);
  session.tuneAddChannelBiasesNCHW(currentConfig,maybeFP16CompileOptions);
  session.tuneSpatialRMSNorm(currentConfig,maybeFP16CompileOptions);

  //Copy 5x5 conv parameters over from 3x3 conv parameters
  //Don't spend the time to separately tune, just assume they're reasonable
  currentConfig.conv5x5.transLocalSize0 = currentConfig.conv3x3.transLocalSize0;
  currentConfig.conv5x5.transLocalSize1 = currentConfig.conv3x3.transLocalSize1;
  currentConfig.conv5x5.untransLocalSize0 = currentConfig.conv3x3.untransLocalSize0;
  currentConfig.conv5x5.untransLocalSize1 = currentConfig.conv3x3.untransLocalSize1;
  currentConfig.conv5x5.untransLocalSize2 = currentConfig.conv3x3.untransLocalSize2;

  out << "Done tuning" << endl;
  out << "------------------------------------------------------" << endl;
  tunedConfig = currentConfig;
}

string OpenCLTuner::defaultDirectory(bool makeDir, const string& homeDataDirOverride) {
  string dir = HomeData::getHomeDataDir(true,homeDataDirOverride);
  dir += "/opencltuning";
  if(makeDir)
    MakeDir::make(dir);
  return dir;
}

string OpenCLTuner::defaultFileName(const string& gpuName, int nnXLen, int nnYLen, int trunkNumChannels, int modelVersion) {
  string gpuNameForFile;
  for(int i = 0; i<gpuName.length(); i++) {
    char c = gpuName[i];
    if(contains("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", c))
      gpuNameForFile += c;
  }
  return Global::strprintf("tune%d_gpu%s_x%d_y%d_c%d_mv%d.txt", TUNER_VERSION, gpuNameForFile.c_str(), nnXLen, nnYLen, trunkNumChannels, modelVersion);
}

string OpenCLTuner::defaultFileName(const string& gpuName, int nnXLen, int nnYLen, const OpenCLTuner::ModelInfoForTuning& modelInfo) {
  // Include transformer head dim in the key so that convnets (headDim=0) and transformers
  // (headDim>0) don't share tune files, and different transformer architectures are
  // distinguished. midNumChannels differentiates NBT (trunk != mid) from plain transformers.
  string gpuNameForFile;
  for(int i = 0; i<gpuName.length(); i++) {
    char c = gpuName[i];
    if(contains("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", c))
      gpuNameForFile += c;
  }
  if(modelInfo.transformerHeadDim > 0) {
    return Global::strprintf(
      "tune%d_gpu%s_x%d_y%d_c%d_m%d_h%d_mv%d.txt",
      TUNER_VERSION, gpuNameForFile.c_str(), nnXLen, nnYLen,
      modelInfo.trunkNumChannels, modelInfo.midNumChannels,
      modelInfo.transformerHeadDim, modelInfo.modelVersion
    );
  }
  else {
    return Global::strprintf(
      "tune%d_gpu%s_x%d_y%d_c%d_mv%d.txt",
      TUNER_VERSION, gpuNameForFile.c_str(), nnXLen, nnYLen,
      modelInfo.trunkNumChannels, modelInfo.modelVersion
    );
  }
}

static OpenCLTuneParams loadFromTunerFile(const string& fileName, Logger* logger) {
  OpenCLTuneParams loadedParams = OpenCLTuneParams::load(fileName);
  if(!loadedParams.isValid())
    throw StringError("Loaded parameters in " + fileName + " were not valid!");
  if(logger != NULL) {
    string message = "Loaded tuning parameters from: " + fileName;
    logger->write(message);
    if(!logger->isLoggingToStdout() && !logger->isLoggingToStderr())
      cerr << message << endl;
  }
  return loadedParams;
}

static OpenCLTuneParams tuneAndSave(
  const vector<DeviceInfo>& devices, DevicesContext& context, int gpuIdx, int x, int y,
  enabled_t fp16, enabled_t storage, enabled_t compute, enabled_t tensorCores,
  const OpenCLTuner::ModelInfoForTuning& model, bool full, Logger* logger, const string& fileName
) {
  OpenCLTuneParams results;
  OpenCLTuner::tune(
    OpenCLTuneParams{},devices,context,gpuIdx,OpenCLTuner::DEFAULT_BATCH_SIZE,x,y,
    fp16,storage,compute,tensorCores,model,full,OpenCLTuner::DEFAULT_WINOGRAD_3X3_TILE_SIZE,
    logger,cerr,/*verboseErrors=*/false,/*verboseTuner=*/false,results
  );
  OpenCLTuneParams::save(fileName,results);
  return results;
}

OpenCLTuneParams OpenCLTuner::loadOrAutoTune(
  string openCLTunerFile,
  const string& homeDataDirOverride,
  const string& gpuName,
  int gpuIdxForTuning,
  Logger* logger,
  bool openCLReTunePerBoardSize,
  int nnXLen,
  int nnYLen,
  enabled_t testFP16Mode,
  enabled_t testFP16StorageMode,
  enabled_t testFP16ComputeMode,
  enabled_t testFP16TensorCoresMode,
  OpenCLTuner::ModelInfoForTuning modelInfo,
  bool full
) {
  if(openCLTunerFile != "") {
    return loadFromTunerFile(openCLTunerFile,logger);
  }

  string dir = OpenCLTuner::defaultDirectory(true,homeDataDirOverride);
  openCLTunerFile = dir + "/" + OpenCLTuner::defaultFileName(gpuName, nnXLen, nnYLen, modelInfo);

  //Try loading the config for the proper size
  try {
    return loadFromTunerFile(openCLTunerFile,logger);
  }
  catch(const StringError&) {}

  //If not re-tuning per board size, then check if the tune config for the full size is there
  //And set the nnXLen and nnYLen we'll use for tuning to the full size
  if(!openCLReTunePerBoardSize) {
    nnXLen = NNPos::MAX_BOARD_LEN;
    nnYLen = NNPos::MAX_BOARD_LEN;
    openCLTunerFile = dir + "/" + OpenCLTuner::defaultFileName(gpuName, nnXLen, nnYLen, modelInfo);
    try {
      return loadFromTunerFile(openCLTunerFile,logger);
    }
    catch(const StringError&) {}
  }

  //No configs found at all, so now autotune
  if(logger != NULL) {
    logger->write("No existing tuning parameters found or parseable or valid at: " + openCLTunerFile);
    logger->write("Performing autotuning");
    logger->write("*** On some systems, this may take several minutes, please be patient ***");
  }
  if(logger == NULL || (!logger->isLoggingToStdout() && !logger->isLoggingToStderr())) {
    cerr << "No existing tuning parameters found or parseable or valid at: " << openCLTunerFile << endl;
    cerr << "Performing autotuning" << endl;
    cerr << "*** On some systems, this may take several minutes, please be patient ***" << endl;
  }

  vector<DeviceInfo> allDeviceInfos = DeviceInfo::getAllDeviceInfosOnSystem(logger);
  if(gpuIdxForTuning < 0 || gpuIdxForTuning >= allDeviceInfos.size())
    throw StringError("Requested gpuIdxForTuning for autotuning was not a valid device: " + Global::intToString(gpuIdxForTuning));
  if(allDeviceInfos[gpuIdxForTuning].name != gpuName)
    throw StringError(
      "Requested gpuIdxForTuning for autotuning expected a device with name " +
      gpuName + " but found a device with name " + allDeviceInfos[gpuIdxForTuning].name
    );

  bool enableProfiling = true;
  DevicesContext devicesContext(allDeviceInfos, {gpuIdxForTuning}, logger, enableProfiling);

  OpenCLTuneParams results = tuneAndSave(
    allDeviceInfos,devicesContext,gpuIdxForTuning,nnXLen,nnYLen,
    testFP16Mode,testFP16StorageMode,testFP16ComputeMode,testFP16TensorCoresMode,
    modelInfo,full,logger,openCLTunerFile
  );
  if(logger != NULL)
    logger->write("Done tuning, saved results to " + openCLTunerFile);
  if(logger == NULL || (!logger->isLoggingToStdout() && !logger->isLoggingToStderr()))
    cerr << "Done tuning, saved results to " << openCLTunerFile << endl;

  return results;

}

void OpenCLTuner::autoTuneEverything(
  const string& homeDataDirOverride,
  int gpuIdxForTuning,
  Logger* logger,
  enabled_t /*useFP16Mode*/,
  bool full
) {
  // Always probe fp16 capabilities (Auto), regardless of the requested precision: the tuning file
  // records hardware capabilities, which must not depend on this run's fp16 preference. Otherwise a
  // tune performed under useFP16=false caches "no FP16 support" and later fp16 runs silently inherit
  // it. Actual fp16 usage is gated separately by the backend from useFP16Mode. (void useFP16Mode.)
  const enabled_t testFP16Mode = enabled_t::Auto;
  const enabled_t testFP16StorageMode = enabled_t::Auto;
  const enabled_t testFP16ComputeMode = enabled_t::Auto;
  const enabled_t testFP16TensorCoresMode = enabled_t::Auto;

  if(logger != NULL) {
    logger->write("Performing autotuning for ALL neural net configurations needed for the run!");
    logger->write("*** If this has not already been done, it may take some time, please be patient ***");
  }
  if(logger == NULL || (!logger->isLoggingToStdout() && !logger->isLoggingToStderr())) {
    cerr << "Performing autotuning for ALL neural net configurations needed for the run!" << endl;
    cerr << "*** If this has not already been done, it may take some time, please be patient ***" << endl;
  }

  vector<DeviceInfo> allDeviceInfos = DeviceInfo::getAllDeviceInfosOnSystem(logger);
  bool enableProfiling = true;
  DevicesContext devicesContext(allDeviceInfos, {gpuIdxForTuning}, logger, enableProfiling);
  //Relookup the gpuIdx to handle the case where it was -1 and the user requested a default
  //DevicesContext will have found the default for us.
  gpuIdxForTuning = devicesContext.findGpuExn(gpuIdxForTuning)->info.gpuIdx;
  if(gpuIdxForTuning < 0 || gpuIdxForTuning >= allDeviceInfos.size())
    throw StringError("Requested gpuIdxForTuning for autotuning was not a valid device: " + Global::intToString(gpuIdxForTuning));

  string gpuName = allDeviceInfos[gpuIdxForTuning].name;

  //Just hardcodedly tune all the models that KataGo's main run uses.
  static_assert(NNModelVersion::latestModelVersionImplemented == 17, "");
  // Use named dimensions rather than depending on the struct's member order.
  auto model = [](int version, int trunk, int mid, int regular, int gpool, int heads = 0, int ffn = 0) {
    ModelInfoForTuning info;
    info.modelVersion = version;
    info.maxConvChannels1x1 = info.maxConvChannels3x3 = info.trunkNumChannels = trunk;
    info.midNumChannels = mid;
    info.regularNumChannels = regular;
    info.gpoolNumChannels = gpool;
    if(heads > 0) {
      info.transformerHeadDim = info.transformerVHeadDim = 32;
      info.transformerNumHeads = info.transformerNumKVHeads = heads;
      info.transformerFFNChannels = ffn;
    }
    return info;
  };
  const ModelInfoForTuning modelInfos[] = {
    // Version, trunk, mid, regular, global pool
    model(8, 96, 96, 64, 32),
    model(8, 128, 128, 96, 32),
    model(8, 192, 192, 128, 64),
    model(8, 256, 256, 192, 64),
    model(10, 256, 256, 192, 64),
    model(10, 320, 320, 224, 96),
    model(11, 384, 192, 128, 64),
    model(14, 384, 192, 128, 64),
    model(15, 512, 256, 192, 64),
    model(16, 512, 256, 192, 64),
    // Transformers also specify the head count and FFN width.
    model(17, 384, 192, 144, 48, 6, 512),
    model(17, 512, 256, 192, 64, 8, 768),
    model(17, 768, 384, 288, 96, 12, 1152),
  };

  for(const ModelInfoForTuning& modelInfo : modelInfos) {
    int nnXLen = NNPos::MAX_BOARD_LEN;
    int nnYLen = NNPos::MAX_BOARD_LEN;
    string dir = OpenCLTuner::defaultDirectory(true,homeDataDirOverride);
    string openCLTunerFile = dir + "/" + OpenCLTuner::defaultFileName(gpuName, nnXLen, nnYLen, modelInfo);
    try {
      loadFromTunerFile(openCLTunerFile,logger);
      continue;
    }
    catch(const StringError&) {}

    tuneAndSave(
      allDeviceInfos,devicesContext,gpuIdxForTuning,nnXLen,nnYLen,
      testFP16Mode,testFP16StorageMode,testFP16ComputeMode,testFP16TensorCoresMode,
      modelInfo,full,logger,openCLTunerFile
    );
    if(logger != NULL)
      logger->write("Saved tuning results to " + openCLTunerFile);
    if(logger == NULL || (!logger->isLoggingToStdout() && !logger->isLoggingToStderr()))
      cerr << "Saved tuning results to " << openCLTunerFile << endl;
  }

  if(logger != NULL)
    logger->write("All neural net configs autotuned");
  if(logger == NULL || (!logger->isLoggingToStdout() && !logger->isLoggingToStderr()))
    cerr << "All neural net configs autotuned" << endl;
}


#endif
