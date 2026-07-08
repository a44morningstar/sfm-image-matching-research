# Deep Learning-based Image Matching for Structure-from-Motion

This project investigates whether replacing the traditional SIFT-based image matching stage with the GIM (DKM) matcher can improve the quality and efficiency of a classical Structure-from-Motion (SfM) pipeline for 3D reconstruction.

The work includes the analysis of 42 modern image matching algorithms, integration of GIM (DKM) into the Deep-Image-Matching framework, and an experimental evaluation of the resulting reconstruction quality.

> This work was completed as part of my Bachelor's thesis in Computer Science. The full thesis is available in Russian.

## Research Objectives

The main objectives of this project were:

- review modern image matching algorithms;
- compare classical and deep-learning approaches;
- integrate GIM (DKM) into Deep-Image-Matching;
- evaluate reconstruction quality;
- analyze reconstruction results.

## Algorithm Selection
As part of this project, I reviewed 42 modern image matching algorithms. The algorithms were compared based on reconstruction quality, robustness, computational efficiency, and compatibility with the existing reconstruction pipeline.

The evaluation included classical local-feature methods, transformer-based approaches, dense matching methods and recent state-of-the-art deep learning models.

![Bubble Chart of the algorithms](images/bubble_chart.png)

Based on this review, **GIM (DKM)** was selected for further integration due to its robustness and reconstruction quality.


## Pipeline
The reconstruction pipeline combines Deep-Image-Matching with COLMAP.

The proposed modification replaces the default SIFT-based matching stage with GIM (DKM), while keeping the remaining reconstruction pipeline unchanged.
![SfM pipeline](images/sfm_pipeline.png)

## My Contribution
During this project I:

- studied 42 state-of-the-art image matching algorithms;
- selected GIM (DKM) after literature analysis;
- implemented its integration into the Deep-Image-Matching framework;
- replaced the default SIFT-based matching stage;
- evaluated reconstruction quality on a real image sequence;
- compared the resulting point clouds.

## Results
To quantitatively assess the performance of the proposed module, its results were compared against those obtained using the previous feature matching method, SIFT. The table summarizes the key evaluation metrics obtained on the same image dataset, with reconstruction parameters and feature matching methods being the only variables.

| Metric | SIFT | GIM (DKM) |
|--------|-----:|----------:|
| Number of images | 144 | 144 |
| Number of matched image pairs | 6,650 | 10,296 |
| Number of registered cameras | 144 | 144 |
| Number of sparse points | 59,594 | 64,215 |
| Number of dense points | 4,540,697 | 4,985,959 |
| Reconstruction time | ~10 h | ~6 h |

![](images/model_comparison.jpg)

The integration of GIM (DKM) significantly increased the number of successfully matched image pairs, resulting in denser sparse and dense reconstructions.

Despite producing more correspondences, the modified pipeline also reduced the total reconstruction time due to more reliable feature matching.

These results demonstrate that modern deep learning-based matching methods can improve both reconstruction quality and computational efficiency.

## Repository Structure
```text
src/
    reconstruction pipeline

integration/
    GIM (DKM) integration

images/
    figures

docs/
    bachelor thesis
```

## Technologies
Python • PyTorch • OpenCV • COLMAP • Deep-Image-Matching • GIM (DKM)

## References
- [Deep-Image-Matching](https://github.com/3DOM-FBK/deep-image-matching?utm_source=chatgpt.com)
- [GIM](https://github.com/xuelunshen/gim?utm_source=chatgpt.com)
- [COLMAP](https://colmap.github.io/?utm_source=chatgpt.com)

## Author

Anastasia Kuzmina  
Computer Vision & Machine Learning Enthusiast  
GitHub: https://github.com/a44morningstar