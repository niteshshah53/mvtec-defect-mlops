// Usage: defect-inspect <model folder> <image or folder>...
// Prints one JSON line per image. Exit code: 0 = all good, 1 = defect found, 2 = error.

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <vector>

#include "inspector.hpp"

namespace fs = std::filesystem;

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "Usage: defect-inspect <model folder> <image or folder>...\n";
    return 2;
  }
  // ONNX Runtime sends usage data to Microsoft unless this is set.
  setenv("ORT_DISABLE_TELEMETRY", "1", 0);

  try {
    std::vector<fs::path> paths;
    for (int i = 2; i < argc; ++i) {
      if (fs::is_directory(argv[i])) {
        for (const auto& entry : fs::recursive_directory_iterator(argv[i])) {
          if (entry.path().extension() == ".png") paths.push_back(entry.path());
        }
      } else {
        paths.emplace_back(argv[i]);
      }
    }
    std::sort(paths.begin(), paths.end());

    Inspector inspector(argv[1], 4);
    bool defect_found = false;
    for (const auto& path : paths) {
      cv::Mat image = cv::imread(path.string(), cv::IMREAD_COLOR);
      if (image.empty()) throw std::runtime_error("cannot read image " + path.string());
      cv::cvtColor(image, image, cv::COLOR_BGR2RGB);
      const Result result = inspector.inspect(image);
      defect_found = defect_found || result.is_defective;
      std::cout << nlohmann::json{{"image", path.string()},
                                  {"score", result.score},
                                  {"is_defective", result.is_defective},
                                  {"inference_ms", result.inference_ms}}
                << std::endl;
    }
    return defect_found ? 1 : 0;
  } catch (const std::exception& error) {
    std::cerr << "Error: " << error.what() << "\n";
    return 2;
  }
}
