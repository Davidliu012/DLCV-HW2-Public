# Initialize inflect engine for number-to-word conversion
import json
import os

model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")


id2label = json.load(open("id2label.json"))

prompts = []
for i in range(50):
    prompts.append(f"A photo of {id2label[str(i)]}.")

# Initialize the dataset
images_dataset = []

# Specify the folder containing the images
folder_path = "/content/clip_zeroshot/val"

# Iterate over each file in the directory
for filename in os.listdir(folder_path):
    # Check if the filename follows the desired pattern (e.g., "id_XXX.png")
    if filename.endswith(".png"):
        # Extract the id from the filename (assuming it's the part before the first "_")
        label = filename.split("_")[0]

        # Load the image
        image = Image.open(os.path.join(folder_path, filename))

        # Get the label from the id2label dictionary
        prompt = id2label[label]

        # Append the tuple (image, id, label) to the dataset
        images_dataset.append([image, label, prompt])

print(prompts)

output_probs = []
# Process each image
total = len(images_dataset)
correct = 0
with torch.no_grad():
    for data in enumerate(images_dataset):
        # Get the image, label, and prompt
        image, label, prompt = data

        # Preprocess the image
        inputs = processor(text=prompts, images=image, return_tensors="pt", padding=True)

        # Perform zero-shot classification
        outputs = model(**inputs)

        # Get the logits
        logits_per_image = outputs.logits_per_image

        # Get the probabilities
        probs = logits_per_image.softmax(dim=1)
        predicted_label = probs.argmax().item()

        if predicted_label == int(label):
            correct += 1

print(f"Accuracy: {correct/total}")
