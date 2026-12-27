// Compares the resize with values computed by Pillow 12:
//   Image.fromarray(a).resize((3, 2), Image.Resampling.BILINEAR)

#include <cstdlib>
#include <iostream>

#include "inspector.hpp"

int main() {
  cv::Mat image(5, 7, CV_8UC3);
  for (int y = 0; y < image.rows; ++y) {
    for (int x = 0; x < image.cols; ++x) {
      image.at<cv::Vec3b>(y, x) =
          cv::Vec3b((y * 37 + x * 53) % 256, (y * 91 + x * 11) % 256, (x * x * 7) % 256);
    }
  }
  const int expected[2][3][3] = {{{82, 88, 9}, {160, 112, 70}, {93, 136, 189}}, {{156, 96, 9}, {121, 120, 70}, {130, 144, 189}}};

  const cv::Mat result = resize_like_training(image, 2, 3);
  for (int y = 0; y < 2; ++y) {
    for (int x = 0; x < 3; ++x) {
      for (int c = 0; c < 3; ++c) {
        const int actual = result.at<cv::Vec3b>(y, x)[c];
        if (std::abs(actual - expected[y][x][c]) > 1) {
          std::cerr << "row " << y << ", column " << x << ", channel " << c << ": "
                    << actual << " instead of " << expected[y][x][c] << "\n";
          return 1;
        }
      }
    }
  }
  std::cout << "resize matches Pillow\n";
  return 0;
}
