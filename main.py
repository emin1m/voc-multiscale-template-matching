#Libraries
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import cv2
from sklearn.metrics import precision_score, recall_score, f1_score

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




# Template matching for validation image
threshold = [0.1,0.15,0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8] 

# Scales olma sebebi validation içinde görüntü bazen tüm görüntüde bazen küçük bir kısmında olabilir. Bu yüzden farklı boyutlarda eşleştirme yapıyoruz.
scales = [256, 212, 164, 128, 96, 64]

def apply_template_matching(val_image, train_templates, scales):
    best_score = -1
    best_class = None
    best_location = None
    best_size = None
    best_template_shape = None

    for class_name in classes:
        for template in train_templates[class_name]:

            for size in scales:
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



""" Preprocess adiminda bütün veriler 256x256 boyutuna getirilmiştir. Bu yüzden tekrar imsizee resize vb etme ihtiyaci yoktur. 
Fakat validation datasinda görüntü bazen tüm görüntüde bazen küçük bir kisimda olabilir. Bu yüzden farkli boyutlarda eşleştirme yapiyoruz."""

# Read validation data

val_labels = labels_df[labels_df["split"] == "val"] 

validation_results = []

for index,row in val_labels.iterrows():

    true_class = row["class_name"]
    image_name = row["saved_filename"]

    image_path = os.path.join(val_path, true_class, image_name)

    val_image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    best_class, best_location, best_size, best_template_shape, best_score = apply_template_matching(val_image, train_templates, scales)

    validation_results.append({
        "true_class": true_class,
        "predicted_class": best_class,
        "score": best_score,
        "location": best_location,
        "size": best_size,
        "template_shape": best_template_shape
    })


    print(f"Validation Image: {image_name}, True Class: {true_class}, Predicted Class: {best_class}, Score: {best_score:.4f}, Location: {best_location}, Size: {best_size}, Template Shape: {best_template_shape}")


# Try thresholds to find the best one
threshold_results = []
all_labels = classes + ["no match"]

for thresold_value in threshold:

    y_true = []
    y_pred = []

    for results in validation_results:

        y_true.append(results["true_class"])

        if results["score"] >= thresold_value:
            y_pred.append(results["predicted_class"])
        else:
            y_pred.append("no match")

        #Acuracy hesaplama
    true = 0
    total = len(y_true)

    for true_class, predicted_class in zip(y_true, y_pred):
        if true_class == predicted_class:
            true += 1
    accuracy = true / total 
    threshold_results.append({
        "threshold": thresold_value,
        "accuracy": accuracy
    })
    print(f"Threshold: {thresold_value}, Accuracy: {accuracy:.4f}")
                
    precision = precision_score(y_true, y_pred, labels=all_labels, average='weighted', zero_division=0)
    recall = recall_score(y_true, y_pred, labels=all_labels, average='weighted', zero_division=0)
    f1 = f1_score(y_true, y_pred, labels=all_labels, average='weighted', zero_division=0)

    threshold_results.append({
        "threshold": thresold_value,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1
    })

    print(f"Threshold: {thresold_value}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1 Score: {f1:.4f}")





best_threshold = max(threshold_results, key=lambda x: x["accuracy"])
print(f"Best Threshold: {best_threshold['threshold']}, Best Accuracy: {best_threshold['accuracy']:.4f}")


