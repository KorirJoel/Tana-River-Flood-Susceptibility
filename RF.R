# Load Libraries
#install.packages("xgboost", "gbm", "adabag" )
install.packages("data.table")
install.packages("randomForest")  # Install randomForest if not installed
library(randomForest)
library(gbm)
library(xgboost)
library(adabag)
library(raster)       # For geospatial data
library(sp)           # Spatial data handling
library(caret)
library(sf)
library(classInt)
library(e1071)
library(dplyr)
library(caTools)
library(data.table)
library(ggplot2)
library(pROC)
# Load and Prepare Data
# Assume `data` is a DataFrame with predictors (e.g., slope, elevation) and a target column `flooded`.
# Target: 1 (flooded), 0 (not flooded)
set.seed(123)
flood_points<-st_read("D:/5.1/project/sentinel 1 SAR/2018/sample_points.shp")
View(flood_points)

set.seed(123)
split <- sample.split(flood_points$status, SplitRatio = 0.7)

# Create training and testing datasets
training_data <- flood_points[split == TRUE, ]
testing_data <- flood_points[split == FALSE, ]
colnames(training_data)

# Remove geometry column from train data
training_data_selected <- st_drop_geometry(training_data)[c(1:15)]
View(training_data_selected)
# Remove geometry column from test data
test_data_prepared <- st_drop_geometry(testing_data)[c(1:15)]
View(test_data_prepared)

# Extract Features and Target
trainX <- as.matrix(as.data.frame(training_data_selected[, -1]))
trainY <- as.numeric(as.character(training_data_selected$status))
testX <- as.matrix(as.data.frame(test_data_prepared[, -1]))
testY <- as.numeric(as.character(test_data_prepared$status))
View(trainX)
View(trainY)
View(testX)
View(testY)

# Train Random Forest Model
set.seed(123)  # For reproducibility
#rf_model <- randomForest(x = trainX, y = factor(trainY), ntree = 100, mtry = 3, importance = TRUE)
rf_model <- randomForest(
  x = trainX,                  # Training data
  y = factor(trainY),           # Labels (factor for classification)
  ntree = 500,       #300           # Increase number of trees
  mtry = 10,          # 3          # Keep mtry as 3, but try tuning this with cross-validation
  importance = TRUE,            # Track variable importance
  nodesize = 80,     #5            # Minimum number of samples in leaf node to prevent overfitting
  maxnodes = 300       #30          # Limit max terminal nodes in trees
)
# View the Random Forest Model
print(rf_model)


# Make probability predictions on the test set (type = "prob" returns class probabilities)
rf_prob <- predict(rf_model, testX, type = "prob")

# The probability for class 1 (flooded) is in the second column of the matrix
rf_prob_flooded <- rf_prob[, 2]

# Convert probabilities to binary predictions (threshold = 0.5)
rf_class <- ifelse(rf_prob_flooded > 0.5, 1, 0)

print(rf_class)
# Evaluate the model performance
conf_matrix <- confusionMatrix(factor(rf_class), factor(testY))
print(conf_matrix)
# Overall Accuracy (OA) - part of confusionMatrix output
oa <- conf_matrix$overall['Accuracy']
cat("Overall Accuracy (OA):", oa, "\n")

# Kappa Coefficient
kappa <- conf_matrix$overall['Kappa']
cat("Kappa Coefficient:", kappa, "\n")

# F1-Score (from confusion matrix)
F1_Score <- function(pred, true) {
  conf <- table(pred, true)
  precision <- conf[2, 2] / sum(conf[2, ])
  recall <- conf[2, 2] / sum(conf[, 2])
  f1 <- 2 * ((precision * recall) / (precision + recall))
  return(f1)
}
f1_score <- F1_Score(rf_class, testY)
cat("F1-Score:", f1_score, "\n")

# AUC - Area Under the ROC Curve
# For AUC, we need probabilities, so we calculate them for each model
# Combine the probabilities for the ensemble model

# Calculate AUC
roc_curve <- roc(testY, rf_class)
auc_value <- auc(roc_curve)
cat("AUC:", auc_value, "\n")

# RMSE - Root Mean Squared Error
rmse <- sqrt(mean((rf_class - testY)^2))
cat("RMSE:", rmse, "\n")

# MAE - Mean Absolute Error
mae <- mean(abs(rf_class - testY))
cat("MAE:", mae, "\n")

# R-squared (R²)
rsq <- 1 - sum((rf_class - testY)^2) / sum((testY - mean(testY))^2)
cat("R-squared:", rsq, "\n")

# Precision (Positive Predictive Value)
precision <- conf_matrix$byClass["Pos Pred Value"]

# Recall (Sensitivity or True Positive Rate)
recall <- conf_matrix$byClass["Sensitivity"]

cat("Precision:", precision, "\n")
cat("Recall:", recall, "\n")

# Now, let's plot the ROC curve and calculate the AUC
roc_curve <- roc(testY, rf_prob_flooded)  # testY is your true labels
plot(roc_curve, main = "ROC Curve for Ensemble Model")

# Generate Flood Susceptibility Map
# Assume `raster_data` contains predictor rasters stacked into a RasterStack.
library(raster)

# Specify the folder containing your raster files
raster_folder <- "D:/5.1/project/sentinel 1 SAR/2018/flood factors/unclassified/"

# List all raster files in the folder (assuming they are .tif files)
raster_files <- list.files(path = raster_folder, pattern = "\\.tif$", full.names = TRUE)
print(raster_files)



flood_factors <- stack(raster_files)
print(flood_factors)
names(flood_factors)[11] <- "spi"  # Rename flow_accum.1 to twi
names(flood_factors)[14] <- "twi"

# Specify the desired order of layers by their names
desired_order <- c("twi", "tri", "tpi", "spi", "soil_type", "slope", "profile_cu", "ppt", "plan_curva", "ndvi", "lulc", "elevation", "dtoS", "aspect")

# Reorder the RasterStack based on the desired order
flood_factors <- flood_factors[[desired_order]]

# Check the order
print(names(flood_factors)) 



# Convert the raster stack to a data frame
library(terra)
flood_factors_terra <- rast(flood_factors)  # Convert to a terra object if not already
flood_factors_df <- as.data.frame(flood_factors_terra, xy = TRUE, na.rm = TRUE)

flood_factors_df_edited <-flood_factors_df[, 3:16]
View(flood_factors_df_edited)
# View the structure of the data frame
head(flood_factors_df_edited)
# Assuming 'svm_model' is your trained model and flood_factors_df contains all predictor variables


# Predict probabilities on the raster data (same as above)
rf_raster_prob <- predict(rf_model, newdata = flood_factors_df_edited, type = "prob")
rf_raster_prob_flooded <- rf_raster_prob[, 2]



# Convert probabilities to binary predictions
# Define natural breaks for the predicted probabilities
#breaks <- classIntervals(rf_raster_prob, n = 5, style = "quantile")$brks


# Classify the predicted probabilities into 5 categories
#classified_fsm <- cut(rf_raster_prob_flooded, breaks = breaks, include.lowest = TRUE, labels = FALSE)

# Check the classification
#table(classified_fsm)



flood_factors_df$predicted_status <- rf_raster_prob_flooded
View(flood_factors_df)
# Create an empty raster based on one of the original layers in the stack
template_raster <- raster(flood_factors)

# Initialize the raster with NA values
predicted_raster <- template_raster
values(predicted_raster) <- NA


predicted_raster[cellFromXY(predicted_raster, flood_factors_df[, c("x", "y")])] <- flood_factors_df$predicted_status

# Plot the raster
plot(predicted_raster)

smoothed_raster <- focal(predicted_raster, w = matrix(1, 3, 3), fun = mean, na.rm = TRUE)

# Plot smoothed raster
plot(smoothed_raster, main = "Smoothed Flood Susceptibility Map", 
     col = c("green", "blue", "yellow", "orange", "darkred"))


# Define the output file path for the GeoTIFF
output_raster_path <- "E:/5.1/project/sentinel 1 SAR/2018/RF_FSM.tif"

# Export the classified raster as a GeoTIFF file
writeRaster(smoothed_raster, output_raster_path, format = "GTiff", overwrite = TRUE)
