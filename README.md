# Machine Learning Based Simulation of a Black Hole

This project was completed as part of the examination for the course "Machine Learning in Physics" in my masters. The goal of the project was to simulate the particle density around a black hole using probabilistic update rules and, using these density profiles, evaluate how well certain types of ML architectures (multilayer perceptron (MLP), convolutional neural network (CNN), and a transformer) are able to learn the underlying physics and generate a rollout given an initial frame.

The project consists of five parts + a report:
 1. Sim: simulation of the black hole including probablistic updating rules. Contains a description of the underlying physics.
 2. FCN: Contains a notebook for data preparation and normalization, which is used across all neural network architectures (FCN, CNN, and Transformer). The notebook also includes the data preparation and training pipeline for the fully connected MLP.
 3. CNN: Contains a notebook for the data preparation and training pipeline for the UNET CNN. 
 4. Transformer: Contains a notebook for the data preparation and training pipeline for the ViT. 
 5. Plots: Contains a notebook with plotting code for the report.
 6. Machine_Learning_Exam.pdf: report.

For each NN several files are generated to evaluate the models and their performance: 
- `frames_*.npy`: numpy files containing numerical data of a rollout.
- `*.mp4`/`*.gif`: video of the rollout.
- `predictions_*.npy`: y_pred of the test set.

# Remarks

- A grid search should have been implemented to systematically distinguish between different neural network architectures and random seeds. Instead, these configurations have been handled in a somewhat ad hoc manner.
- In line with the radial symmetry of the simulations, polar coordinates were added to the training data to provide the model with spatial awareness. In hindsight, using $\cos(\theta)$, $\sin(\theta)$, or both would have been more appropriate, as this avoids the discontinuity between $0$ and $2\pi$. For the FCN, artefacts arising from this discontinuity were mitigated by additionally including Cartesian coordinates in the training data.
