
# GridPulse
### Residential Electricity Usage Pattern Clustering for Energy Optimization

## Project Overview
GridPulse is an interactive dashboard developed to
analyse residential electricity consumption patterns
using unsupervised machine learning.

The project identifies household usage archetypes
based on electricity consumption characteristics
and provides interactive visualizations to explore
the clustering results.

## Objectives
- Analyse residential electricity usage patterns.
- Identify distinct household consumption archetypes.
- Compare clustering algorithms.
- Explore the relationship between household usage
  patterns and socioeconomic characteristics.
- Support data-driven energy optimization insights.

## Dataset
The study uses the London Smart Meter dataset.

The research analysis focuses on a sample of 500
households. The original dataset contains household
electricity consumption readings collected over time.

## Methodology
The project follows the CRISP-DM methodology:

1. Business Understanding
2. Data Understanding
3. Data Preparation
4. Modelling
5. Evaluation
6. Deployment

## Machine Learning Models
- K-Means
- DBSCAN
- Agglomerative Hierarchical Clustering (AHC)

## Evaluation Metrics
- Silhouette Score
- Davies-Bouldin Index
- Calinski-Harabasz Index

## Key Findings
- K-Means achieved the highest Silhouette Score
  among the evaluated clustering models.
- Two residential usage archetypes were identified.
- Household consumption patterns differed in their
  average daily electricity consumption and variability.

## Dashboard Features
- Overview
- Usage Patterns
- Cluster Profiles
- Model Evaluation
- Socioeconomic Insights

## Technologies Used
- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Matplotlib

## Limitations
The study uses a sample of households from the
London Smart Meter dataset and historical data.
The findings may not directly represent other
countries or current residential consumption patterns.

## How to Run

1. Clone this repository.
2. Install the required dependencies.
3. Run the Streamlit application.

## Author
Final Year Project – Bachelor of Information Technology
(Big Data Analytics)
