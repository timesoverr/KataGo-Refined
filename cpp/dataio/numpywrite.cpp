#include "../dataio/numpywrite.h"

#include <cstring>
#include <limits>
#include <type_traits>
#include "../core/test.h"

#ifndef NO_LIBZIP
#include <mutex>
#include <zip.h>
#endif

using namespace std;

#if !defined(BYTE_ORDER) || (BYTE_ORDER != LITTLE_ENDIAN && BYTE_ORDER != BIG_ENDIAN)
#error Define BYTE_ORDER to be equal to either LITTLE_ENDIAN or BIG_ENDIAN
#endif

// The explicit instantiations below are the supported NumPy element types.
// Single-byte values are endian independent. Header length is always little endian.
template <typename T>
NumpyBuffer<T>::NumpyBuffer(const vector<int64_t>& shp) : shape(shp) {
  static_assert(TOTAL_HEADER_BYTES % sizeof(T) == 0);
  testAssert(!shape.empty());
  const char order = sizeof(T) == 1 ? '|' : (BYTE_ORDER == LITTLE_ENDIAN ? '<' : '>');
  const char kind = std::is_same_v<T,bool> ? 'b' : std::is_floating_point_v<T> ? 'f' : std::is_signed_v<T> ? 'i' : 'u';
  dtype = string{order,kind} + std::to_string(sizeof(T));

  headerLen = TOTAL_HEADER_BYTES / sizeof(T);
  const uint64_t capacity = std::min<uint64_t>(
    std::numeric_limits<int64_t>::max(),std::numeric_limits<size_t>::max()/sizeof(T)
  ) - headerLen;
  dataLen = 1;
  for(int64_t dim: shape) {
    // Check before multiplying, including the fixed header in the allocation bound.
    StringError::raiseIf(dim <= 0 || (uint64_t)dataLen > capacity / (uint64_t)dim, "NumpyBuffer shape overflows");
    dataLen *= dim;
  }

  const string prefix = "{'descr':'" + dtype + "','fortran_order':False,'shape':(";
  shapeStartByte = prefix.size()+10;
  dataIncludingHeader = new T[headerLen+dataLen];
  data = dataIncludingHeader + headerLen;
  char* s = reinterpret_cast<char*>(dataIncludingHeader);
  memcpy(s,"\x93NUMPY\x01\x00",8);
  s[8] = (char)((TOTAL_HEADER_BYTES-10) & 0xff);
  s[9] = (char)((TOTAL_HEADER_BYTES-10) >> 8);
  memcpy(s+10,prefix.data(),prefix.size());
}

template <typename T>
NumpyBuffer<T>::~NumpyBuffer() {
  delete[] dataIncludingHeader;
}

template <typename T>
int64_t NumpyBuffer<T>::getActualDataLen(int64_t numWriteableRows) const {
  if(numWriteableRows < 0 || numWriteableRows > shape.front())
    throw StringError("NumpyBuffer row count exceeds the allocated batch");
  return (dataLen / shape.front()) * numWriteableRows;
}

// Only the leading dimension changes for a partial batch. Construct the new
// shape before touching the previous header, so a failed write leaves it valid.
template <typename T>
uint64_t NumpyBuffer<T>::prepareHeaderWithNumRows(int64_t numWriteableRows) {
  const int64_t elements = getActualDataLen(numWriteableRows);
  string dims = std::to_string(numWriteableRows);
  if(shape.size() == 1)
    dims += ',';  // A one-element Python tuple needs a trailing comma.
  for(size_t i = 1; i<shape.size(); i++)
    dims += "," + std::to_string(shape[i]);
  dims += ")}";
  if(shapeStartByte + dims.size() >= TOTAL_HEADER_BYTES)
    throw StringError("Numpy header is too long, datatype and shape are too long");

  char* s = reinterpret_cast<char*>(dataIncludingHeader);
  memcpy(s+shapeStartByte,dims.data(),dims.size());
  std::fill(s+shapeStartByte+dims.size(),s+TOTAL_HEADER_BYTES-1,' ');
  s[TOTAL_HEADER_BYTES-1] = '\n';
  return TOTAL_HEADER_BYTES + (uint64_t)elements * sizeof(T);
}

template struct NumpyBuffer<float>;
template struct NumpyBuffer<double>;
template struct NumpyBuffer<bool>;
template struct NumpyBuffer<uint8_t>;
template struct NumpyBuffer<uint16_t>;
template struct NumpyBuffer<uint32_t>;
template struct NumpyBuffer<uint64_t>;
template struct NumpyBuffer<int8_t>;
template struct NumpyBuffer<int16_t>;
template struct NumpyBuffer<int32_t>;
template struct NumpyBuffer<int64_t>;

#ifdef NO_LIBZIP

static void throwZipError() {
  throw StringError("KataGo was built without libzip library, unable to create zip file or write training data");
}

ZipFile::ZipFile(const string& fName)
  :fileName(fName),file(NULL)
{
  (void)file;
  throwZipError();
}

ZipFile::~ZipFile() {
}

void ZipFile::writeBuffer(const char* /*nameWithinZip*/, void* /*data*/, uint64_t /*numBytes*/) {
  throwZipError();
}

void ZipFile::close() {
  throwZipError();
}

#else

struct ZipError {
  zip_error_t value;
  ZipError() { zip_error_init(&value); }
  ~ZipError() { zip_error_fini(&value); }
  ZipError(const ZipError&) = delete;
  ZipError& operator=(const ZipError&) = delete;
};

ZipFile::ZipFile(const string& fName)
  :fileName(fName),file(NULL)
{
  ZipError zipError;
  zip_source_t* zipFileSource = zip_source_file_create(fileName.c_str(),0,-1,&(zipError.value));
  if(zipFileSource == NULL)
    throw StringError("Could not open zip file " + fileName + " due to error " + zip_error_strerror(&(zipError.value)));
  zip_t* fileHandle;
  {
    //libzip before 1.9.0 lazily initializes static state on the first open without synchronization, so concurrent
    //first opens can wrongly fail with a read-only error (https://github.com/nih-at/libzip/issues/289).
    static std::mutex openMutex;
    std::lock_guard<std::mutex> lock(openMutex);
    fileHandle = zip_open_from_source(zipFileSource, ZIP_CREATE | ZIP_TRUNCATE, &(zipError.value));
  }
  file = fileHandle;
  if(file == NULL) {
    zip_source_free(zipFileSource);
    throw StringError("Could not open zip file " + fileName + " due to error " + zip_error_strerror(&(zipError.value)));
  }
}

ZipFile::~ZipFile() {
  if(file != NULL)
    zip_discard((zip_t*)file);
}

void ZipFile::writeBuffer(const char* nameWithinZip, void* data, uint64_t numBytes) {
  if(file == nullptr)
    throw StringError("Cannot write to closed zip file " + fileName);
  zip_source_t* dataSource = zip_source_buffer((zip_t*)file,data,numBytes,0);
  if(dataSource == NULL)
    throw StringError(
      "Could not initialize zip write data buffer for " + string(nameWithinZip) +
      " within " + fileName + " due to error " + zip_strerror((zip_t*)file)
    );

  zip_int64_t idx = zip_file_add((zip_t*)file, nameWithinZip, dataSource, ZIP_FL_OVERWRITE);
  if(idx < 0) {
    zip_source_free(dataSource);
    throw StringError(
      "Could not write to " + string(nameWithinZip) +
      " within zip file " + fileName + " due to error " + zip_strerror((zip_t*)file)
    );
  }
}

void ZipFile::close() {
  if(file == nullptr)
    return;
  int result = zip_close((zip_t*)file);
  if(result < 0)
    throw StringError("Could not close zip file " + fileName + " due to error " + zip_strerror((zip_t*)file));
  else
    file = NULL;
}

#endif
