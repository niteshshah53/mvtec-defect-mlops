// Runs an exported defect model on images, without Python.
#pragma once

#include <onnxruntime_cxx_api.h>

#include <filesystem>
#include <opencv2/core.hpp>
#include <vector>

struct Result {
  float score;
  bool is_defective;
  double inference_ms;
};

// Makes an 8-bit RGB image smaller or larger. Uses the same smoothing triangle filter
// as Pillow in the Python service. OpenCV's own bilinear resize skips pixels when it
// makes an image smaller, and the model then returns different scores.
cv::Mat resize_like_training(const cv::Mat& image, int height, int width);

class Inspector {
 public:
  // The folder contains model.onnx and metadata.json.
  Inspector(const std::filesystem::path& folder, int threads);

  // Expects an 8-bit RGB image.
  Result inspect(const cv::Mat& image);

 private:
  Ort::Env env_;
  Ort::Session session_{nullptr};
  float threshold_ = 0;
  int height_ = 0;
  int width_ = 0;
  std::vector<float> input_;
};
