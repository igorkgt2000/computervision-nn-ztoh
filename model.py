# CNN model for classifying images of zebras, horses, lions, and tigers

import torch
import torch.nn as nn
import torchvision.models as models

# BigCatStripesCNN is our neural network class that uses ResNet18 architecture as a base
# We fine-tune the network using pretrained ImageNet weights
class BigCatStripesCNN(nn.Module):

    # __init__ is where we build the model architecture
    def __init__(self, num_classes=4):
        
        # super() is needed so Python knows our class properly inherits from nn.Module
        super(BigCatStripesCNN, self).__init__()

        # Load ResNet18 architecture with pretrained ImageNet weights for fine-tuning
        self.resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

        # Get the number of features that ResNet outputs before classification
        # We need this to build our custom classifier layer that fits properly
        num_features = self.resnet.fc.in_features

        # Replace ResNet's final layer with our own Sequential layer
        # We build our own classifier because we need to classify 4 classes (zebra, horse, lion, tiger)
        # Structure:
        # - Dropout(0.5) randomly turns off 50% of neurons during training to prevent overfitting
        # - Linear layer takes all features and reduces to 512 dimensions (fewer weights to train)
        # - ReLU() adds non-linearity so the network can learn complex patterns
        # - Dropout(0.3) again to prevent overtraining
        # - Linear layer goes from 512 to num_classes, one output for each class we classify
        self.resnet.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )
        
    # forward is where the magic happens - when you call model(image), the image goes through the entire network here
    def forward(self, x):
        # Image x goes through the entire ResNet model including our custom classifier
        # Returns the classification output
        return self.resnet(x)
    
    # Helper function to see how large the model actually is
    def count_parameters(self):
        # Count all the weights together
        # requires_grad means these are weights that will be trained, not frozen parameters
        return sum(p.numel() for p in self.parameters() if p.requires_grad)