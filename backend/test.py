import torch
from PIL import Image
from torchvision import transforms
from model import HedgehogCNN

model = HedgehogCNN()
model = torch.load("hedgehog.pt", weights_only=False)

model.eval()

transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor()
])

def classify_image(image_path):
    # Load image
    image = Image.open(image_path).convert("RGB")

    # Convert to tensor
    image = transform(image)

    # Add batch dimension: [1, 3, 64, 64]
    image = image.unsqueeze(0)

    # Run model
    with torch.no_grad():
        output = model(image)

    # Interpret prediction
    probabilities = torch.softmax(output, dim=1)

    prediction = torch.argmax(probabilities, dim=1).item()
    confidence = probabilities[0][prediction].item()

    classification = "Hedgehog" if prediction == 1 else "Not Hedgehog"

    return classification, confidence


# Example
result, confidence = classify_image("test.png")

print(f"Classification: {result}")
print(f"Confidence: {confidence:.2%}")