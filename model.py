import torch
import torch.nn as nn

class FashionCNN(nn.Module):
    def __init__(self):
        super(FashionCNN, self).__init__()
        self.brain = nn.Sequential(
            # Convolutional block: Looks for patterns like zippers, sleeves, and shoelaces
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            # Classification block: Flattens shapes and makes the decision
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.3),  # Anti-Overfitting Defense
            nn.Linear(128, 10) # 10 Outputs corresponding to our 10 clothing categories
        )

    def forward(self, x):
        return self.brain(x)