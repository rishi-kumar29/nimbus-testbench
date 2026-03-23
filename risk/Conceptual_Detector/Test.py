#from Conceptual_Detector import ConceptualMisalignmentDetector
from conceptual_alignment_d import ConceptualMisalignmentDetector
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression,Lasso
from sklearn.ensemble import RandomForestClassifier
import numpy as np
import warnings

warnings.filterwarnings("ignore", message="X does not have valid feature names")

# Load dataset
data = load_breast_cancer(as_frame=True)
df = data.frame  # pandas DataFrame

# Features and target
#features = df.columns[:-1].tolist()  # all features
features = ['mean radius',  'mean texture' , 'mean perimeter' , 'mean area']
#features = ['mean radius',
# 'mean texture',
# 'mean perimeter',
# 'mean area',
# 'worst texture',
# 'worst perimeter']


target = 'target'

# Train a simple model
model = LogisticRegression(max_iter=1000)
model.fit(df[features], df[target])


detector = ConceptualMisalignmentDetector(
    data=df,
    model=model,
    features=features, 
    target_var=target,
    method='shap',
    expected_sign='positive'
)

print(detector.summary_table())


detector = ConceptualMisalignmentDetector(
    data=df,
    model=model,
    features=features,  
    target_var=target,
    method='pdp',
    expected_sign='positive'
)

print(detector.summary_table())



detector = ConceptualMisalignmentDetector(
    data=df,
    model=model,
    features=features,  
    target_var=target,
    method='ale',
    expected_sign='positive'
)

print(detector.summary_table())

# Initialize the misalignment detector
results_lime = ConceptualMisalignmentDetector(
    data=df,
    features=features,
    target_var=target,
    model=model,
    method="lime", 
    expected_sign="positive"  
)

print(results_lime.summary_table())

# Initialize the misalignment detector
results_corr = ConceptualMisalignmentDetector(
    data=df,
    features=features,
    target_var=target,
    model=model,
    method="correlation", 
    expected_sign="positive"  
)

print(results_corr.summary_table())

# Initialize the misalignment detector
results_perm = ConceptualMisalignmentDetector(
    data=df,
    features=features,
    target_var=target,
    model=model,
    method="permutation", 
    expected_sign="positive"  
)

results_perm.summary_table()

# Initialize the misalignment detector
results_ice = ConceptualMisalignmentDetector(
    data=df,
    features=features,
    target_var=target,
    model=model,
    method="ice", 
    expected_sign="positive"  
)
print(results_ice.summary_table())