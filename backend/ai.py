from model import HedgehogCNN
import torch
from PIL import Image
from torchvision import transforms
from model import HedgehogCNN
import base64
import io

model = HedgehogCNN()
model.load_state_dict(torch.load("best_1798836803_hedgehog_cnn.pt", weights_only=True))

model.eval()

transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor()
])

def recognize_hedgehog(image):
    with torch.no_grad():
        output = model(image)
    
        # Interpret prediction
        probabilities = torch.softmax(output, dim=1)
    
        prediction = torch.argmax(probabilities, dim=1).item()
        confidence = probabilities[0][prediction].item()
    
        classification = "yes" if prediction == 1 else "no"
    
        return classification, confidence

def transform_image(imgstring):
    imgdata = base64.b64decode(imgstring)
    # Load image
    image = Image.open(io.BytesIO(imgdata)).convert('RGB')

    # Convert to tensor
    image = transform(image)

    # Add batch dimension: [1, 3, 64, 64]
    image = image.unsqueeze(0)

    return image