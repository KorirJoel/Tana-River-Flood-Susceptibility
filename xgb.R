# Load Libraries
#install.packages("xgboost", "gbm", "adabag" )
install.packages("data.table")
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
# Train GBM Model
xgb_data <- xgb.DMatrix(data = trainX, label = trainY)
xgb_model <- xgboost(
  data = xgb_data,
  max.depth = 6,               # Reduce tree depth to prevent overfitting
  eta = 0.001,     #0.03  #0.1           # Lower learning rate for smoother decision boundaries
  nrounds = 100,  #100  #500           # More boosting rounds for better generalization
  subsample = 0.7,             # Prevent overfitting by using 70% of data per round
  colsample_bytree = 0.6,      # Reduce column sampling for better feature selection
  min_child_weight = 5,        # Increase minimum child weight to reduce small splits
  gamma = 0.1,                 # Add regularization to smooth decision boundaries
  objective = "binary:logistic",
  verbose = 0
)


xgb_pred <- predict(xgb_model, xgb.DMatrix(testX))
xgb_class <- ifelse(xgb_pred > 0.5, 1, 0)

print(xgb_pred)


# Create confusion matrix for evaluating performance
conf_matrix <- confusionMatrix(factor(xgb_class), factor(testY))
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
f1_score <- F1_Score(xgb_class, testY)
cat("F1-Score:", f1_score, "\n")

# AUC - Area Under the ROC Curve
# For AUC, we need probabilities, so we calculate them for each model
# Combine the probabilities for the ensemble model

# Calculate AUC
roc_curve <- roc(testY, xgb_class)
auc_value <- auc(roc_curve)
cat("AUC:", auc_value, "\n")

# RMSE - Root Mean Squared Error
rmse <- sqrt(mean((xgb_class - testY)^2))
cat("RMSE:", rmse, "\n")

# MAE - Mean Absolute Error
mae <- mean(abs(xgb_class - testY))
cat("MAE:", mae, "\n")

# R-squared (R²)
rsq <- 1 - sum((xgb_class - testY)^2) / sum((testY - mean(testY))^2)
cat("R-squared:", rsq, "\n")

# Extract Precision and Recall from confusion matrix
precision <- conf_matrix$byClass["Pos Pred Value"]  # Precision = TP / (TP + FP)
recall <- conf_matrix$byClass["Sensitivity"]        # Recall = TP / (TP + FN)

cat("Precision:", precision, "\n")
cat("Recall:", recall, "\n")

# Now, let's plot the ROC curve and calculate the AUC
roc_curve <- roc(testY, xgb_pred)  # testY is your true labels
plot(roc_curve, main = "ROC Curve for Ensemble Model")

# Generate Flood Susceptibility Map
# Assume `raster_data` contains predictor rasters stacked into a RasterStack.
library(raster)

# Specify the folder containing your raster files
raster_folder <- "D:/5.1/project/sentinel 1 SAR/2018/flood factors/unclassified/"

# List all raster files in the folder (assuming they are .tif files)
raster_files <- list.files(path = raster_folder, pattern = "\\.tif$", full.names = TRUE)
print(raster_files)


# Rename the unexpected layers in the raster stack

flood_factors <- stack(raster_files)
print(names(flood_factors))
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
View(flood_factors_df)
flood_factors_df_edited <-flood_factors_df[, 3:16]
View(flood_factors_df_edited)
# View the structure of the data frame
head(flood_factors_df_edited)
# Assuming 'svm_model' is your trained model and flood_factors_df contains all predictor variables


# Predict Flood Susceptibility

xgb_raster_pred <- predict(xgb_model, xgb.DMatrix(as.matrix(flood_factors_df_edited)))


View(xgb_raster_pred)
print(xgb_raster_pred)

# Convert probabilities to binary predictions
# Define natural breaks for the predicted probabilities
#breaks <- classIntervals(xgb_raster_pred, n = 5, style = "equal")$brks


# Classify the predicted probabilities into 5 categories
#classified_fsm <- cut(xgb_raster_pred, breaks = breaks, include.lowest = TRUE, labels = FALSE)

# Check the classification
#table(classified_fsm)



flood_factors_df$predicted_status <- xgb_raster_pred
View(flood_factors_df)
# Create an empty raster based on one of the original layers in the stack
template_raster <- raster(flood_factors)

# Initialize the raster with NA values
predicted_raster <- template_raster
values(predicted_raster) <- NA


predicted_raster[cellFromXY(predicted_raster, flood_factors_df[, c("x", "y")])] <- flood_factors_df$predicted_status
# Plot the raster
plot(predicted_raster)
# Open a new graphics window
windows()  # Alternative on Windows
plot(predicted_raster, main = "Flood Susceptibility Map", col = c("green", "blue", "yellow", "orange", "darkred"))

smoothed_raster <- focal(predicted_raster, w = matrix(1, 3, 3), fun = mean, na.rm = TRUE)
# Define the output file path for the GeoTIFF
output_raster_path <- "D:/5.1/project/sentinel 1 SAR/2018/XGB_FSM2.tif"

# Export the classified raster as a GeoTIFF file
writeRaster(smoothed_raster, output_raster_path, format = "GTiff", overwrite = TRUE)
