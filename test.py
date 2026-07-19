#Libraries
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import cv2

best_scale = [256, 212, 164, 128, 96, 64]
threshold = 0.6
# Dataset paths and classes
dataset_path =  "dataset_voc_recognition"

train_path = dataset_path + "\\train"
test_path = dataset_path + "\\test"
val_path = dataset_path + "\\val"
labels_path = dataset_path + "\\labels.csv"

classes = ["aeroplane", "bicycle", "bird", "boat", "bus", "car", "cat", "chair", "dog", "person"]


'''Training datasi oluşturuken annotationda bahsedilen kutu içine alinarak crop edilmiş ve 256x256 haline getirilmiştir Bu sadece train datasi için yapilmistir.
Bu sebepten dolayi tekrar box içine alma ihtiyaci yoktur fakat genede doğru sekilde crop edilip edilmediğini görmek için box içine alma işlemi yapilmistir.'''


# Read training data with annotations
train_images = []
labels_df = pd.read_csv(labels_path) # convert csv to dataframe

train_labels = labels_df[labels_df["split"] == "train"] # take only train datas

train_templates = {class_name: [] for class_name in classes} # store templates for each class

for _,row in train_labels.iterrows():

   class_name = row["class_name"]

   image_name = row["saved_filename"]
   image_path = os.path.join(train_path, class_name, image_name)

   image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

   xmin = int(row["xmin_256"])
   xmax = int(row["xmax_256"])
   ymin = int(row["ymin_256"])
   ymax = int(row["ymax_256"])

   object_crop = image[ymin:ymax, xmin:xmax]
   
   class_id = classes.index(class_name)

   train_templates[class_name].append(object_crop)


image_gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

object_crop = image_gray[ymin:ymax, xmin:xmax]


def apply_template_matching(val_image, train_templates, best_scale):
    best_score = -1
    best_class = None
    best_location = None
    best_size = None
    best_template_shape = None

    for class_name in classes:
        for template in train_templates[class_name]:

            for size in best_scale:
                h,w = template.shape[:2]
                scale_ratio = size / max(h,w) # Görüntü kare olmayabilir bu yüzden en ve boyu oranlamak gerekir

                new_h = int(h * scale_ratio)
                new_w = int(w * scale_ratio)

                resized_template = cv2.resize(template, (new_w,new_h))

                results = cv2.matchTemplate(val_image,resized_template,cv2.TM_CCOEFF_NORMED)

                min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(results) 
        
                if max_val > best_score:

                    best_score = max_val
                    best_class = class_name
                    best_location = max_loc
                    best_size = size
                    best_template_shape = resized_template.shape

    return best_class, best_location, best_size, best_template_shape, best_score

labels_df = pd.read_csv(labels_path) # convert csv to dataframe
test_labels = labels_df[labels_df["split"] == "test"]

test_results = []

for index,row in test_labels.iterrows():
    true_class = row["class_name"]
    image_name = row["saved_filename"]

    imagepath = os.path.join(test_path, true_class, image_name)

    test_image = cv2.imread(imagepath, cv2.IMREAD_GRAYSCALE)

    best_class, best_location, best_size, best_template_shape, best_score = apply_template_matching(test_image, train_templates, best_scale)

    if best_score >= threshold:
        predicted_class = best_class
    else:
        predicted_class = "no match"
    
    test_results.append({
        "true_class": true_class,
        "predicted_class": predicted_class,
        "best_score": best_score,
        "best_location": best_location,
        "best_size": best_size,
        "best_template_shape": best_template_shape
    })
    print(f"Test Image: {image_name}, True Class: {true_class}, Predicted Class: {best_class}, Score: {best_score:.4f}, Location: {best_location}, Size: {best_size}, Template Shape: {best_template_shape}")


# Test accuracy

true = 0
false = 0
total = len(test_results)

for result in test_results:
    true_class = result["true_class"]
    predicted_class = result["predicted_class"]
    if predicted_class == true_class:
        true += 1  
    else:
        false += 1

accuracy = true / total * 100
print(f"Test Accuracy: {accuracy:.2f}%")


from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix, classification_report, ConfusionMatrixDisplay

#Evaluate

y_true = []
y_pred = []

for result in test_results:
    y_true.append(result["true_class"])
    y_pred.append(result["predicted_class"])

all_labels = classes + ["no match"]

precision = precision_score(y_true, y_pred, labels=all_labels, average='weighted', zero_division=0)

recall = recall_score(y_true, y_pred, labels=all_labels, average='weighted', zero_division=0)

f1 = f1_score(y_true, y_pred, labels=all_labels, average='weighted', zero_division=0)

print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1 Score: {f1:.4f}")

#Confusion Matrix

cm = confusion_matrix(y_true, y_pred, labels=all_labels)
fig,ax = plt.subplots(figsize=(10,10))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=all_labels)

disp.plot(ax=ax, cmap=plt.cm.Blues, xticks_rotation=45)
ax.set_title("Confusion Matrix")

plt.savefig("confusion_matrix.png", dpi=300,bbox_inches='tight')


