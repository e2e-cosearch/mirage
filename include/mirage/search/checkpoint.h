#pragma once

#include <cstdio>
#include <fstream>
#include <string>

namespace mirage {
namespace search {

// Callers serialize access. A killed writer leaves the previous snapshot
// intact; an unfinished search never creates the completed-cache filename.
template <typename Value>
bool write_search_checkpoint(char const *filename,
                             Value const &value,
                             bool complete) {
  std::string path(filename);
  if (!complete) {
    path += ".partial";
  }
  std::string temporary = path + ".tmp";
  std::ofstream stream(temporary, std::ios::trunc);
  stream << value;
  stream.close();
  if (!stream || std::rename(temporary.c_str(), path.c_str()) != 0) {
    return false;
  }
  if (complete) {
    std::remove((std::string(filename) + ".partial").c_str());
  }
  return true;
}

} // namespace search
} // namespace mirage
