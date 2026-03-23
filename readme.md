# nimbus_testbench SDK — Validation & Risk Libraries

**Nimbus** is the library ecosystem powering **Nimbus Uno** — a validator‑first, cloud‑agnostic platform that streamlines the full model validation lifecycle. Nimbus brings production‑grade testing, diagnostics, and governance to both statistical and machine‑learning models without forcing data/model migration. It enables teams to validate where the models and data already live, while standardizing methods and reporting across the enterprise.

> Why Nimbus Uno + Nimbus_Testbench SDK?
- **Validator‑first design**: APIs and reports match real validation workflows (conceptual soundness, segmentation, drift, robustness, back‑test overfit, etc.).
- **Cloud‑agnostic & no‑code friendly**: Works in notebooks, CI pipelines, or inside governed platforms; can be wrapped behind low‑code UIs.
- **Depth over genericity**: Libraries encode years of validation practice — capabilities you won’t find in generic ML platforms — to meet regulatory and audit needs.

---

## Installation

> From source (recommended during active development)

```bash
git clone <your-private-repo-url>.git nimbus_testbench
cd nimbus_testbench
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -U pip wheel
pip install -e .[all]
```

> From ZIP file

1. Download the `nimbus_testbench.zip` file
2. Extract the ZIP file to your desired location
3. Navigate to the extracted directory and install:

```bash
# Extract the ZIP file (if not already extracted)
unzip nimbus_testbench.zip  # On Windows, use your preferred extraction tool
cd nimbus_testbench

# Create virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install dependencies and package
pip install -U pip wheel
pip install -e .[all]
```

> From PyPI

```bash
pip install nimbus_testbench
```

> Minimal install (runtime only)

```bash
pip install -e .
```

> Optional extras

- Plotting: `pip install plotly matplotlib`
- Time‑series models: `pip install statsmodels prophet`
- Gradient boosting: `pip install xgboost lightgbm catboost`

---

## Quick Start

```python
# Example: run a sensitivity analysis on a trained model
from nimbus_testbench.testing.sensitivity.feature_perturbation import FeatureSensitivityAnalyzer

analyzer = FeatureSensitivityAnalyzer(predict_fn=model.predict, X=X_valid)
result   = analyzer.analyze(perturbation_method='percentage', perturbation_magnitude=0.1)
summary  = result['summary']          # table of sensitivity scores & flags
details  = result['details']          # per‑sample deltas

# visualize
analyzer.visualize(summary, details, interactive=False)
```

---

## Capabilities Matrix

| Capability | Description | Import Path(s) | Business Impact | Practical Usage | Category |
|---|---|---|---|---|---|
| Conceptual Misalignment Detection | Prevents nonsensical credit decisions by ensuring predictors align conceptually. | nimbus_testbench.interpretability.alignment_inspector | Prevents nonsensical credit decisions | Validate retail/wholesale scorecard conceptual soundness. | Model Validation & Testing |
| Segment-Level Error Slicing | Catches weak model segments by analyzing subpopulation errors. | nimbus_testbench.testing.performance.error_slicing | Catches weak model segments | Detect MSME lending differences across urban/rural areas. | Model Validation & Testing |
| Scenario-Based Stress Testing | Simplifies CCAR/DFAST compliance by automating macro stress scenarios. | nimbus_testbench.stress_testing.scenario_engine | Simplifies CCAR/DFAST compliance | Assess PD/LGD shifts under downturn conditions. | Stress Testing |
| Robustness Testing | Prevents fragile predictions from input noise. | nimbus_testbench.testing.time_series_robustness  ·  nimbus_testbench.testing.classification_robustness | Prevents fragile predictions from input noise | Evaluate stability to minor income changes. | Model Validation & Testing |
| Drift Detection | Maintains model validity by monitoring drift. | nimbus_testbench.testing.resilience.synthetic_drift | Prevents silent model failures | Identify profile shifts post marketing campaigns. | Model Validation & Testing |
| Heterogeneity Blind Spot Detection | Tailors models for distinct customer segments. | nimbus_testbench.models.mixture_of_experts | Improves segment coverage | Segment wholesale portfolios by industry behavior. | Model Validation & Testing |
| Fairness and Bias Detection | Prevents discrimination and litigation risk. | nimbus_testbench.testing.fairness.bias_detection | Ensures model fairness | Audit approvals for gender/age fairness. | Model Interpretation |
| Conceptual Alignment Reporting | Provides business-aligned explanations. | nimbus_testbench.risk.reporting.governance_reporter | Business-aligned explanations | Upload governance-ready reports for audit. | Model Interpretation |
| Feature Sensitivity Analysis | Avoids overreliance on volatile inputs. | nimbus.testing.sensitivity.feature_perturbation | Avoids overreliance on volatile inputs | Identify excessive dependence on income volatility. | Model Validation & Testing |
| Parameter Stability Monitoring | Prevents unstable model performance over time. | nimbus.testing.parameter_stability_analyzer | Prevents unstable model P&L | Ensure stability in LGD parameter retraining. | Model Validation & Testing |
| Backtest Overfit Detection | Handles model collapse risk in new regimes. | nimbus.model_weakness.backtest_overfit_detector | Handles model collapse in new regimes | Validate collections models against historical vintages. | Model Validation & Testing |
| Non-Linearity Detection | Prevents mispricing in derivative models. | nimbus.model_weakness.non_linearity_checker | Prevents mispricing in derivatives | Validate PD/LTV monotonicity. | Model Validation & Testing |
| GenAI Functions | GenAI model monitoring and evaluation | — | — | GenAI model monitoring and evaluation | GenAI |

---

## Capability Guides

### Conceptual Misalignment Detection

**Summary**: Prevents nonsensical credit decisions by ensuring predictors align conceptually.

**Business Impact**: Prevents nonsensical credit decisions  
**Practical Usage**: Validate retail/wholesale scorecard conceptual soundness.  
**Library Category**: Model Validation & Testing  
**Import Path(s)**: `nimbus_testbench.interpretability.alignment_inspector`

**Usage Example:**
```python
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from nimbus_testbench.risk.Conceptual_Detector import ConceptualMisalignmentDetector

# Load dataset
data = load_breast_cancer(as_frame=True)
df = data.frame
df['target'] = data.target

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(df[['mean radius', 'mean texture', 'mean perimeter']], df['target'])

# Initialize detector with SHAP method
detector = ConceptualMisalignmentDetector(
    data=df,
    features=['mean radius', 'mean texture', 'mean perimeter'],
    target_var='target',
    model=model,
    expected_sign='positive',  # Expect all features to have positive impact
    method='shap'  # Options: 'shap', 'coeff', 'pdp', 'ale', 'lime', 'correlation'
)

# Full data analysis
print(detector.summary_table())
detector.plot()

# Individual observation analysis
obs_detector = ConceptualMisalignmentDetector(
    data=df,
    features=['mean radius', 'mean texture', 'mean perimeter'],
    target_var='target',
    model=model,
    expected_sign='positive',
    method='shap',
    obs_index=5  # Analyze specific observation
)
print(obs_detector.individual_analysis_report())
obs_detector.plot()

# Range of observations analysis
detector.plot_observation_range(range(1, 8))
comprehensive_report = detector.display_all_observations_report(max_display=10)
print(comprehensive_report)
```


### Segment-Level Error Slicing

**Summary**: Catches weak model segments by analyzing subpopulation errors.

**Business Impact**: Catches weak model segments  
**Practical Usage**: Detect MSME lending differences across urban/rural areas.  
**Library Category**: Model Validation & Testing  
**Import Path(s)**: `nimbus_testbench.testing.performance.error_slicing`

**Usage Example:**
```python
import pandas as pd
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from nimbus_testbench.testing.performance.error_slicing import Dataset, TestSuite

# Load dataset
df = pd.read_csv("SimuCredit_OOD2.csv")

# Initialize dataset
ds = Dataset(df)
ds.set_target("Status")  # Set target column
ds.set_random_split(test_size=0.3, shuffle=True, random_state=123)

# Train model
model = LogisticRegression(max_iter=500).fit(ds.train_x, ds.train_y)

# Initialize test suite
ts = TestSuite(ds, model)

# Diagnose accuracy table (train vs test)
accuracy_result = ts.diagnose_accuracy_table(metric='auc', threshold=0.5)
print(accuracy_result.table)

# Diagnose slicing accuracy with uniform binning
slicing_result = ts.diagnose_slicing_accuracy(
    features=("Mortgage", "Amount Past Due"),  # Features to slice by
    method='uniform',  # Options: 'uniform', 'quantile', 'xgb'
    bins=10,
    metric='auc',
    threshold=0.65
)
slicing_result.plot()
print(slicing_result.table)

# Regression example
ds.set_target("Balance")
ds.set_random_split()
reg_model = LinearRegression().fit(ds.train_x, ds.train_y)
ts_reg = TestSuite(ds, reg_model)

reg_result = ts_reg.diagnose_slicing_accuracy(
    features=("Mortgage",),
    method='quantile',
    bins=10,
    metric='r2',
    threshold=0.5
)
reg_result.plot()
print(reg_result.table)
```


### Scenario-Based Stress Testing

**Summary**: Simplifies CCAR/DFAST compliance by automating macro stress scenarios.

**Business Impact**: Simplifies CCAR/DFAST compliance  
**Practical Usage**: Assess PD/LGD shifts under downturn conditions.  
**Library Category**: Stress Testing  
**Import Path(s)**: `nimbus_testbench.stress_testing.scenario_engine`

**Usage Example – Credit Risk Stress Testing:**

```python
import logging
from pathlib import Path
import pandas as pd
import plotly.express as px

from nimbus_testbench.stress_testing.scenario_engine.core import load_data, create_plotly_table
from nimbus_testbench.stress_testing.scenario_engine.credit_risk.mapping_config import (
    CreditPortfolioConfig,
    CreditModelConfig
)
from nimbus_testbench.stress_testing.scenario_engine.credit_risk.scenario_engine import CreditStressTester
from nimbus_testbench.stress_testing.scenario_engine.credit_risk.reporting import (
    run_batch_stress_test,
    plot_summary_bar,
    plot_summary_table,
    plot_combined_timeseries,
)

# Input File Paths
portfolio_path = "credit_portfolio.csv"
mapping_path   = "credit_model_mapping.csv"

scenario_files = {
    "Supervisory Baseline": "Table_2A_Supervisory_Baseline_Domestic.csv",
    "Severely Adverse":    "Table_3A_Supervisory_Severly_Adverse_Domestic.csv",
}

# Configuration – map CSV column names to required fields
port_config = CreditPortfolioConfig(
    asset_id_col="asset_id",
    segment_col="segment",
    ead_col="ead",
    pd_col="pd",
    lgd_col="lgd",
)

model_config = CreditModelConfig(
    segment_col="segment",
    param_col="parameter_to_stress",
    driver_col="macro_driver",
    coeff_col="coefficient",
    intercept_col="intercept",
)

# Load Data
portfolio_df = load_data(portfolio_path)
mapping_df   = load_data(mapping_path)
scenario_dfs = {name: load_data(path) for name, path in scenario_files.items()}

print(f"Portfolio rows: {len(portfolio_df)}")
print(f"Mapping rows: {len(mapping_df)}")
print(f"Scenarios loaded: {list(scenario_dfs.keys())}")

# Run stress testing for One Scenario
single_label = "Supervisory Baseline"
tester = CreditStressTester(port_config, model_config)

results_df = tester.run_stress_test(
    portfolio_df=portfolio_df,
    scenario_df=scenario_dfs[single_label],
    mapping_df=mapping_df,
)

print(results_df.head())

# Plot EL path
fig = px.line(results_df.reset_index(), x="Date", y="Stressed_EL",
              title=f"{single_label} – Stressed Expected Loss Trend")
fig.show()

# Run Batch for All Scenarios (Comparison)
summary_df, combined_df = run_batch_stress_test(
    portfolio_path=portfolio_path,
    mapping_path=mapping_path,
    scenario_dict=scenario_files,
    portfolio_config=port_config,
    model_config=model_config,
)

plot_summary_table(summary_df).show()
plot_summary_bar(summary_df).show()
plot_combined_timeseries(combined_df).show()

summary_df.to_csv("summary.csv", index=False)
combined_df.to_csv("combined_results.csv", index=False)
```

**Required Data Format for Credit Risk:**

| File | Description |
|---|---|
| `credit_portfolio.csv` | Portfolio exposure with EAD/PD/LGD |
| `credit_model_mapping.csv` | Macro-driver mapping for PD/LGD stress |
| `Table_2A_Supervisory_Baseline_Domestic.csv` | Baseline scenario macro series |
| `Table_3A_Supervisory_Severely_Adverse_Domestic.csv` | Severe macro scenario |

**Portfolio File Schema (`credit_portfolio.csv`):**

| Column | Type | Meaning |
|---|---|---|
| `asset_id` | string | Unique identifier of credit instrument |
| `segment` | category | Retail, Corporate, SME, Credit Card etc. |
| `ead` | float | Exposure at default |
| `pd` | float | Probability of default |
| `lgd` | float | Loss given default |

**Model Mapping File (`credit_model_mapping.csv`):**

| segment | parameter_to_stress | macro_driver | coefficient | intercept |
|---|---|---|---|---|
| Retail_Mortgage | PD | Unemployment rate | 0.005 | 0.010 |
| Corporate_Loan | LGD | CRE Price Index | -0.001 | 0.65 |
| Credit_Card | PD | Unemployment rate | 0.012 | 0.035 |

**Scenario File Format:**

| Date | Unemployment rate | House Price Index (Level) | ... |
|---|---|---|---|
| 2020 Q1 | 3.6 | 212.9 | ... |
| 2020 Q2 | 4.5 | 205.4 | ... |

### Scenario Data Source

The supervisory **Baseline** and **Severely Adverse** scenario datasets used for credit risk stress testing  
(`Table_2A_Supervisory_Baseline_Domestic.csv` and `Table_3A_Supervisory_Severely_Adverse_Domestic.csv`)  
are taken from the **Federal Reserve CCAR 2020 (Dodd-Frank Act Stress Test)** publication.

Dataset Reference (official source):  
- Federal Reserve – DFAST & CCAR 2020 Supervisory Scenarios  
  https://www.federalreserve.gov


**Usage Example – Liquidity Risk Stress Testing:**

```python
import pandas as pd
from nimbus_testbench.stress_testing.scenario_engine.liquidity_risk.calculators import (
    LCRCalculator,
    NSFRCalculator
)
from nimbus_testbench.stress_testing.scenario_engine.liquidity_risk.mapping_config import (
    LCRMappingConfig,
    NSFRMappingConfig
)
from nimbus_testbench.stress_testing.scenario_engine.liquidity_risk.scenario_engine import (
    StressTestEngine
)
from nimbus_testbench.stress_testing.scenario_engine.liquidity_risk.visualizations import (
    render_full_liquidity_dashboard
)

# Load Input Data
raw_df              = pd.read_csv("raw_bank_data.csv")          # GL / balance cashflow data for LCR
map_df              = pd.read_csv("lcr_mapping.csv")            # LCR asset-liability classification + runoff/haircut rules
scenario_defs       = pd.read_csv("scenarios.csv")              # Stress scenario parameters (runoff %, inflow %, HQLA adjustments)

nsfr_balance_df     = pd.read_csv("nsfr_balance_sheet.csv")    # NSFR balance sheet aggregated by asset/liability class
nsfr_mapping_df     = pd.read_csv("nsfr_mapping_with_weights.csv")        # ASF/RSF weight mapping as per Basel III NSFR rules

# Initialize Stress Test Engine
lcr_calc  = LCRCalculator(LCRMappingConfig())
nsfr_calc = NSFRCalculator(NSFRMappingConfig())

engine = StressTestEngine(
    lcr_calculator=lcr_calc,
    nsfr_calculator=nsfr_calc,
    scenario_definitions_df=scenario_defs,
    lcr_mapping_config=LCRMappingConfig()
)

# Run Liquidity Stress
lcr_results  = engine.run_lcr_stress_test(raw_df, map_df)
nsfr_results = engine.run_nsfr_calculation(nsfr_balance_df, nsfr_mapping_df)

# Output
render_full_liquidity_dashboard(lcr_results, nsfr_results)
```

**Required Data Format for Liquidity Risk:**

**1. Raw GL Data (LCR Input) – `raw_bank_data.csv`:**

| Column Name | Description |
|---|---|
| `Account_No` | GL identifier |
| `Account_Name` | Display name (optional for mapping) |
| `Item_Name` | Business line (used to map liquidity class) |
| `Closing_Balance` | Amount outstanding |

**2. LCR Mapping File – `lcr_mapping.csv`:**

| Column | Meaning |
|---|---|
| `GL_Code_Desc` | Match vs Account_Name/Item_Name |
| `LCR_Lineitems_L1` | HQLA / Outflow / Inflow |
| `LCR_Lineitems_L2` | Level-1 / L2A / L2B / Retail etc. |
| `LCR_Lineitems_L3` | Haircut/Runoff category |
| `BS_Lineitems` | Balance sheet class to aggregate |
| `Balance Type` | must be `GL` |

**3. LCR Scenarios – `scenarios.csv`:**

| Scenario ID | Haircut | Runoff_Retail | Runoff_Corporate | Inflows_Retail | decrease_hqla |
|---|---|---|---|---|---|
| Base | 100 | 10 | 40 | 40 | 0 |
| Mild | 100 | 12 | 50 | 35 | 5 |
| Severe | 100 | 18 | 60 | 30 | 10 |

**4. NSFR Balance Sheet Summary – `nsfr_balance_sheet.csv`:**

| BS_Lineitems | Total |
|---|---|
| Cash | 187,299,154,876 |
| Retail Loans | 191,963,810,231 |
| Level 2B HQLA | 195,939,445,961 |

**5. NSFR Mapping / Weights – `nsfr_mapping_with_weights.csv`:**

| BS_Lineitems | NSFR_Lineitems_L1 | NSFR_Weight | Meaning |
|---|---|---|---|
| Retail Term Deposits | ASF | 0.90 | Stable funding available |
| Level 2A HQLA | RSF | 0.15 | Funding required |
| Corporate Loans | RSF | 1.00 | High funding requirement |

**Usage Example – Market Risk Stress Testing:**

```python
import pandas as pd
from nimbus_testbench.stress_testing.scenario_engine.core.data_loader import load_data
from nimbus_testbench.stress_testing.scenario_engine.core.visualizations import create_plotly_table
from nimbus_testbench.stress_testing.scenario_engine.market_risk.loaders import load_custom_csv
from nimbus_testbench.stress_testing.scenario_engine.market_risk.mapping_config import (
    MarketPortfolioConfig,
    MarketMappingConfig
)
from nimbus_testbench.stress_testing.scenario_engine.market_risk.engine import run_market_stress
from nimbus_testbench.stress_testing.scenario_engine.market_risk.visualizations import (
    plot_loss_by_risk_factor,
    plot_loss_distribution,
    plot_loss_by_scenario_group
)

# Input CSV Paths
PATH_PORTFOLIO = "portfolio.csv"       # Portfolio holdings: Asset_ID | Market_Value | Risk_Factor_ID (Exposure file)
PATH_MAPPING   = "mapping.csv"         # Risk-Factor → CCAR mapping (Sheet/Factor/Maturity classification)
PATH_SHOCKS    = "market_shocks.csv"       # Market shock table used for stress scenarios

# Load Data
portfolio_df = load_data(PATH_PORTFOLIO)
mapping_df   = load_data(PATH_MAPPING)
shocks       = load_custom_csv(PATH_SHOCKS)

# Run Market Risk Engine
results = run_market_stress(
    portfolio_df=portfolio_df,
    mapping_df=mapping_df,
    portfolio_config=MarketPortfolioConfig(),       # column names configurable
    mapping_config=MarketMappingConfig(),
    market_shocks=shocks
)

print(f"Total Loss = ${results['total_loss']:,.2f}")

summary_df = pd.DataFrame.from_dict(results["loss_by_risk_factor"],
                                    orient="index", columns=["Loss"]
).reset_index().rename(columns={"index":"Risk_Factor"})

create_plotly_table(summary_df, "Loss by Risk Factor").show()
create_plotly_table(results["detailed_results"], "Asset-Level P&L Breakdown").show()

plot_loss_by_risk_factor(results).show()
plot_loss_distribution(results).show()
plot_loss_by_scenario_group(results).show()
```

**Required Data Format for Market Risk:**

Three input CSVs are required:

| File | Purpose |
|---|---|
| **portfolio.csv** | Holds assets + exposures and assigns each instrument to a Risk Factor |
| **mapping.csv**   | Maps Risk_Factor_ID → CCAR Sheet/Factor (used to read appropriate shock bucket) |
| **market_shocks.csv** | Contains shock magnitudes for each asset class / region / maturity |

**1. Portfolio File – `portfolio.csv`:**

| Column | Description | Example |
|---|---|---|
| `Asset_ID` | Instrument identifier | EQ_US_01 |
| `Market_Value` | Exposure marked-to-market | 10000000 |
| `Risk_Factor_ID` | Connects asset → mapping file | RF_EQ_US |

**2. Risk Factor → CCAR Mapping – `mapping.csv`:**

| Column | Meaning |
|---|---|
| `Risk_Factor_ID` | Must match portfolio |
| `CCAR_Sheet_Name` | Equity / Rates / FX / Commodities etc. |
| `CCAR_Factor_Name` | Country/Ticker Bucket |
| `CCAR_Maturity` | OPTIONAL (10Y/Spot/5Y etc.) |

**3. Market Shock File – `market_shocks.csv`:**

| Column | Description |
|---|---|
| `Group` | Asset class (Rates/FX/Equity/Commodities) |
| `Factor` | Country/Curve/Commodity |
| `Maturity` | 1M/3M/Spot/10Y (nullable) |
| `Shock` | % or bp move applied |


### Robustness Testing

**Summary**: Prevents fragile predictions from input noise.

**Business Impact**: Prevents fragile predictions from input noise  
**Practical Usage**: Evaluate stability to minor income changes.  
**Library Category**: Model Validation & Testing  
**Import Path(s)**: `nimbus_testbench.testing.time_series_robustness  ·  nimbus_testbench.testing.robustness.noise_injection.robustness_testing`

**Usage Example – Classification Robustness:**
```python
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from nimbus_testbench.testing.robustness.noise_injection.robustness_testing import RobustnessTesting

# Load and prepare data
df = pd.read_csv("SimuCredit_OOD2.csv")
X = df.drop("Status", axis=1)
y = df["Status"]

# Train-test split and scaling
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.1, random_state=42, stratify=y
)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
X_test = pd.DataFrame(X_test, columns=X.columns)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Create RobustnessTesting instance
tester = RobustnessTesting(model, X_test, y_test, task_type="classification")

# Run selected robustness tests
robust_results = tester.run_selected_robustness_tests(
    features=["Balance", "Delinquency"], 
    test_types=["Gaussian Noise Test"], 
    metrics=["Recall"]
)

print(robust_results)

# Plot impact
tester.plot_impact(test_type="Gaussian Noise Test", metric="Recall")
```

**Usage Example – Regression Robustness:**
```python
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from nimbus_testbench.testing.robustness.noise_injection.robustness_testing import RobustnessTesting

# Load and prepare data
df = pd.read_csv("iris_data.csv")
X = df.drop('class', axis=1)
y = df['class']  # Using class as regression target (encoded if needed)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.33, random_state=101
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

X_test = pd.DataFrame(X_test, columns=X_train.columns)

# Create RobustnessTesting instance
tester = RobustnessTesting(model, X_test, y_test, task_type="regression")

# Run selected robustness tests
robust_results = tester.run_selected_robustness_tests(
    test_types=["Gaussian Noise Regression Test"]
)

print(robust_results[robust_results["Test Type"] == "Gaussian Noise Regression Test"])

# Plot impact
tester.plot_impact(test_type="Gaussian Noise Regression Test", metric="MSE")
```

**Usage Example – Time-series Robustness:**
```python
# Time-series Robustness
from nimbus_testbench.testing.time_series_robustness import TimeSeriesRobustnessTester
# Load CSV 

df = pd.read_csv("Time_series_Data.csv")   
# Convert ‘Date’ column from ‘YYYY QX’ to datetime (map quarters to first month)  

def quarter_to_datetime(q): 

    year, quarter = q.split(' Q') 

    month = {'1': 1, '2': 4, '3': 7, '4': 10}[quarter]  # Q1->Jan, Q2->Apr, etc. 

    return pd.Timestamp(year=int(year), month=month, day=1) 
df['Date'] = df['Date'].apply(quarter_to_datetime) 
# Set datetime index 
df = df.set_index('Date').sort_index()

X = df[['Nominal GDP growth']] 

y = df['Real GDP growth'] 
X = df[['Nominal GDP growth']] 

y = df['Real GDP growth'] 

# Run all tests + comparisons  

final_results, avg_results, best_models, testers = TimeSeriesRobustnessTester.run_models_and_compare(   

     models=models,   

     X=X,   

     y=y,   

     temporal_cv_splits=5, # Number of folds for Temporal CV 

     missing_fracs= [0.05, 0.1, 0.15], # Fractions of missing data to simulate 

  metrics=['mae', 'rmse'],# Metrics to compute 

plot_metric=True, # Whether to plot metric comparison charts 

plot_actual_vs_pred= True # Whether to plot actual vs predicted charts 
) 
```


### Drift Detection

**Summary**: Maintains model validity by monitoring drift.

**Business Impact**: Prevents silent model failures  
**Practical Usage**: Identify profile shifts post marketing campaigns.  
**Library Category**: Model Validation & Testing  
**Import Path(s)**: `nimbus_testbench.testing.resilience.synthetic_drift`

**Usage Example:**
```python
import pandas as pd
import numpy as np
from nimbus_testbench.testing.resilience.synthetic_drift import detect_data_drift

# Load train and test datasets
train = pd.read_csv("Call_Center_train.csv")
test = pd.read_csv("Call_Center_test.csv")

# Check drift on a feature using Kolmogorov-Smirnov test
result = detect_data_drift(
    train_df=train,
    test_df=test,
    feature="WeekNUM",  # Feature to check for drift
    method="ks",  # Options: "ks", "chi-square", "psi", "jsd", "kl"
    threshold=0.1  # Drift detection threshold
)

# Display results table
print(result.table)  # Shows Score, Threshold, Drift Detected

# Plot distribution comparison
result.plot()
```

**Available Methods:**
- **KS (Kolmogorov-Smirnov)**: For continuous features, tests distribution differences
- **Chi-square**: For categorical features, tests frequency differences
- **PSI (Population Stability Index)**: Measures distribution shift
- **JSD (Jensen-Shannon Divergence)**: Measures distribution divergence
- **KL (Kullback-Leibler Divergence)**: Measures information divergence


### Heterogeneity Blind Spot Detection

**Summary**: Tailors models for distinct customer segments.

**Business Impact**: Improves segment coverage  
**Practical Usage**: Segment wholesale portfolios by industry behavior.  
**Library Category**: Model Validation & Testing  
**Import Path(s)**: `nimbus_testbench.models.mixture_of_experts`

**Usage Example:**
```python
from mixture_of_experts import WeaknessDetectionMoE, WeaknessComparison

# ------------------------------------------------------------
# 1. Load German Credit dataset
# ------------------------------------------------------------
# Make sure to place Credit_Risk_Data.csv in the package root (nimbus/models)
_DATA_PATH = _PKG_ROOT / "Credit_Risk_Data.csv"
df = pd.read_csv(_DATA_PATH)

# Check target column
target = "credit_risk"  # Adjust if different; here good/bad
y = df[target].apply(lambda x: 1 if x=="bad" else 0)  # binary encoding: 1=bad, 0=good
X = df.drop(columns=[target])

# ------------------------------------------------------------
# 1a. Encode categorical/object columns
# ------------------------------------------------------------
X_encoded = X.copy()
cat_cols = X_encoded.select_dtypes(include=['object']).columns.tolist()

# Label encode all categorical columns
label_encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    X_encoded[col] = le.fit_transform(X_encoded[col])
    label_encoders[col] = le  # save for test set if needed

# Split into train/test
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.3, stratify=y, random_state=42
)

# ------------------------------------------------------------
# 2. Train multiple models wrapped with WeaknessDetectionMoE
# ------------------------------------------------------------
wd_lgbm = WeaknessDetectionMoE(
    base_estimator=LGBMClassifier(random_state=42)
).fit(X_train, y_train)

wd_xgb = WeaknessDetectionMoE(
    base_estimator=XGBClassifier(
        use_label_encoder=False, 
        eval_metric="logloss", 
        random_state=42
    )
).fit(X_train, y_train)

wd_lr = WeaknessDetectionMoE(
    base_estimator=LogisticRegression(max_iter=2000)
).fit(X_train, y_train)

models = {
    "LightGBM": wd_lgbm,
    "XGBoost": wd_xgb,
    "LogisticRegression": wd_lr
}

tsc = WeaknessComparison(models=models)

# ------------------------------------------------------------
# 3. Compare slicing accuracy (numeric feature)
# ------------------------------------------------------------
numeric_feature = "duration"  # Example numeric feature
res_slicing = tsc.compare_slicing_accuracy(
    X_test, y_test,
    features=numeric_feature,
    method="quantile", bins=10, metric="AUC", threshold=0.65
)
print("Slicing Accuracy Comparison (Numeric Feature):")
print(res_slicing.table.head())
# res_slicing.plot().show()

# ------------------------------------------------------------
# 4. Compare slicing accuracy (categorical feature)
# ------------------------------------------------------------
categorical_feature = "credit_history"  # use the real column name
res_cat = tsc.compare_slicing_accuracy(
    X_test, y_test,
    features=categorical_feature,
    metric="AUC", threshold=0.6
)

print("Slicing Accuracy Comparison (Categorical Feature):")
print(res_cat.table.head())
# res_cat.plot().show()

# ------------------------------------------------------------
# 5. Compare Residual Feature Importance
# ------------------------------------------------------------
res_fi = tsc.compare_residual_fi(X_test, y_test)
print("Residual Feature Importance Comparison:")
print(res_fi.table.head())
# res_fi.plot().show()

# ------------------------------------------------------------
# 6. Compare Data Drift (PSI)
# ------------------------------------------------------------
features_for_drift = ["duration", "amount", "age"]  # Example numeric features
res_drift = tsc.compare_data_drift(
    X_test, y_test,
    features=features_for_drift,
    distance_metric="PSI",
    psi_method="quantile", psi_bins=10
)
print("Data Drift Comparison:")
print(res_drift.table.head())
# res_drift.plot().show()

# ============================================================
# 7. Direct Diagnostics on a Single Model
# ============================================================
ts = WeaknessDetectionMoE(
    base_estimator=LGBMClassifier(random_state=42), 
    bins=10, threshold=0.65
).fit(X_encoded, y)

# Residual Feature Importance
res = ts.diagnose_residual_fi(X_encoded, y)
print("Residual FI (single model):")
print(res.table.head())
```


### Fairness and Bias Detection

**Summary**: Prevents discrimination and litigation risk.

**Business Impact**: Ensures model fairness  
**Practical Usage**: Audit approvals for gender/age fairness.  
**Library Category**: Model Interpretation  
**Import Path(s)**: `nimbus_testbench.testing.fairness.bias_detection`


**Usage Example: Fairness Testing and Bias Detection on German Credit Risk Data**

```python
from nimbus_testbench.testing.fairness.bias_detection.datasets import StandardDataset
from nimbus_testbench.testing.fairness.bias_detection.metrics import BinaryLabelDatasetMetric, ClassificationMetric
from nimbus_testbench.testing.fairness.bias_detection.algorithms.preprocessing import Reweighing

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from copy import deepcopy

# Load dataset
df = pd.read_csv("german_credit_data.csv")

dataset = StandardDataset(
    df=df,
    label_name="Risk",
    favorable_classes=["good"],
    protected_attribute_names=["Sex"],
    privileged_classes=[["male"]],
    categorical_features=["Housing","Saving accounts","Checking account","Purpose"]
)

# Check fairness before training
metric = BinaryLabelDatasetMetric(dataset,
    unprivileged_groups=[{"Sex":0}],
    privileged_groups=[{"Sex":1}]
)
print("Disparate Impact:", metric.disparate_impact())

# Train baseline model
train, test = dataset.split(2, shuffle=True)
scaler = StandardScaler()

X_train = scaler.fit_transform(train.features)
X_test = scaler.transform(test.features)

clf = LogisticRegression().fit(X_train, train.labels.ravel())

# Predict and evaluate fairness before mitigation
pred = deepcopy(test)
proba = clf.predict_proba(X_test)[:,1]
pred.labels = (proba>=0.5).astype(float).reshape(-1,1)

cm = ClassificationMetric(test, pred,
    unprivileged_groups=[{"Sex":0}],
    privileged_groups=[{"Sex":1}]
)
print("SPD Before:", cm.statistical_parity_difference())

# Apply Reweighing mitigation
rw = Reweighing(unprivileged_groups=[{"Sex":0}], privileged_groups=[{"Sex":1}])
train_rw = rw.fit_transform(train)

clf_rw = LogisticRegression().fit(
    scaler.transform(train_rw.features),
    train_rw.labels.ravel(),
    sample_weight=train_rw.instance_weights
)

# Predict and evaluate fairness after mitigation
mitigated_pred = deepcopy(test)
proba_rw = clf_rw.predict_proba(X_test)[:,1]
mitigated_pred.labels = (proba_rw>=0.5).astype(float).reshape(-1,1)

mitigated_cm = ClassificationMetric(test, mitigated_pred,
    unprivileged_groups=[{"Sex":0}],
    privileged_groups=[{"Sex":1}]
)

print("SPD After:", mitigated_cm.statistical_parity_difference())

```

---

### Available Fairness Mitigation Techniques

In addition to **Reweighing**, the library also supports:

| Technique | Use Case | Import Path |
|----------|----------|-------------|
| **Reweighing** | Pre-processing bias mitigation | `bias_detection.algorithms.preprocessing.Reweighing` |
| **Calibrated Equalized Odds** | Post-processing fairness adjustment | `bias_detection.algorithms.postprocessing.CalibratedEqOdds` |
| **Reject Option Classification** | Improves fairness near decision boundary | `bias_detection.algorithms.postprocessing.RejectOptionClassifier` |
| **Disparate Impact Remover (DI-Remover)** | Removes bias from features | `bias_detection.algorithms.preprocessing.DisparateImpactRemover` |
| **Adversarial Debiasing** | Fairness via adversarial neural network | `bias_detection.algorithms.inprocessing.AdversarialDebiasing` |

> Reweighing example was shown above for clarity — all algorithms follow similar structure  
> (pre-processing ⇒ train model ⇒ post-evaluation fairness metrics)

---

### Minimal Example: Using a Different Algorithm (DI-Remover)

```python
from nimbus_testbench.testing.fairness.bias_detection.algorithms.preprocessing import DisparateImpactRemover

di = DisparateImpactRemover(repair_level=1.0)   # 0=no fix → 1=max repair
train_di = di.fit_transform(train)
```

### Conceptual Alignment Reporting

**Summary**: Provides business-aligned explanations.

**Business Impact**: Business-aligned explanations  
**Practical Usage**: Upload governance-ready reports for audit.  
**Library Category**: Model Interpretation  
**Import Path(s)**: `nimbus_testbench.risk.reporting.governance_reporter`


### Feature Sensitivity Analysis

**Summary**: Avoids overreliance on volatile inputs.

**Business Impact**: Avoids overreliance on volatile inputs  
**Practical Usage**: Identify excessive dependence on income volatility.  
**Library Category**: Model Validation & Testing  
**Import Path(s)**: `nimbus.testing.sensitivity.feature_perturbation`

**Usage Example:**
```python
from nimbus_testbench.testing.sensitivity.feature_perturbation import FeatureSensitivityAnalyzer

# 1. Create synthetic data
X_data, y_data = make_classification(
    n_samples=1000,
    n_features=4,
    n_informative=3,
    n_redundant=0,
    random_state=42
)

# For regression, convert y_data to continuous target (instead of 0/1 classification)
# Just add some noise so it's more like regression data
y_data = y_data + np.random.normal(0, 0.1, size=len(y_data))

# 2. Convert to DataFrame and add categorical column
X_df = pd.DataFrame(X_data, columns=["income", "age", "credit_score", "loan_amt"])
X_df["location"] = np.where(np.random.rand(len(X_df)) > 0.5, "urban", "rural")

# 3. Encode categorical column
label_encoder = LabelEncoder()
X_df["location"] = label_encoder.fit_transform(X_df["location"])

# 4. Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_df, y_data, test_size=0.3, random_state=42)

# 5. Train Lasso regression model
lasso = Lasso(alpha=0.01, random_state=42)
lasso.fit(X_train, y_train)

# 6. Initialize analyzer (for regression use predict instead of predict_proba)
analyzer = FeatureSensitivityAnalyzer(lambda x: lasso.predict(x), X_df)

# 7. Run sensitivity analysis
result = analyzer.analyze(feature='age',perturbation_method='percentage', perturbation_magnitude=0.1,aggregation_method='mean', sensitivity_threshold=None, volatility_threshold=None,
                bootstrap_n=1000, ci=95, random_state=None, display_table=True)

# 8. Visualize results
analyzer.visualize(result['summary'], result['details'], interactive=False)
```


### Parameter Stability Monitoring

**Summary**: Prevents unstable model performance over time.

**Business Impact**: Prevents unstable model P&L  
**Practical Usage**: Ensure stability in LGD parameter retraining.  
**Library Category**: Model Validation & Testing  
**Import Path(s)**: `nimbus_testbench.testing.parameter_stability_analyzer`

**Usage Example:**
```python
from sklearn.linear_model import LinearRegression
import pandas as pd
from nimbus_testbench.testing.parameter_stability_analyzer.rolling_window import RollingWindowTrainer
from nimbus_testbench.testing.parameter_stability_analyzer.coefficient_tracking import CoefficientTracker
from nimbus_testbench.testing.parameter_stability_analyzer.reporting import generate_full_report
from nimbus_testbench.testing.parameter_stability_analyzer.distribution_drift import DistributionDriftAnalyzer

# Load Dataset
data_path = "/path/to/first_30_percent.csv"
data = pd.read_csv(data_path)
print("Data loaded successfully:", data.shape)

# Define Target and Features
target_col = "WS50M_RANGE"   # Target variable (e.g., wind speed range)

# Meteorological predictor features
feature_cols = [
    "PRECTOT",      # Total precipitation
    "PS",           # Surface pressure
    "QV2M",         # Specific humidity at 2 meters
    "T2M",          # Air temperature at 2 meters
    "T2MDEW",       # Dew point temperature
    "T2MWET",       # Wet-bulb temperature
    "T2M_MAX",      # Maximum air temperature
    "T2M_MIN",      # Minimum air temperature
    "T2M_RANGE",    # Temperature range (max-min)
    "TS",           # Surface temperature
    "WS10M",        # Wind speed at 10 meters
    "WS10M_MAX",    # Maximum wind speed at 10 meters
    "WS10M_MIN",    # Minimum wind speed at 10 meters
    "WS10M_RANGE",  # Wind speed range at 10 meters
    "WS50M",        # Wind speed at 50 meters
    "WS50M_MAX",    # Maximum wind speed at 50 meters
    "WS50M_MIN"     # Minimum wind speed at 50 meters
]

# Rolling Window Trainer
trainer = RollingWindowTrainer(
    date_col='date',
    window_size="1Y",       # Each window uses 1 year of data
    step_size="1Y",         # Slide by 1 year each time
    custom_model=LinearRegression()
)

# Partition dataset into windows
windows = trainer.partition_windows(data)
print(f"Total windows created: {len(windows)}")

# Train Models and Track Coefficients
coefficients_df = trainer.train_models_per_window(
    data=data,
    target_col=target_col,
    feature_cols=feature_cols
)

# Track model stability
tracker = CoefficientTracker(coefficients_df)

# Display coefficients table
tracker.display_table()

# Plot coefficient evolution across windows
fig = tracker.plot_coefficient_paths()
fig.show()

# Plot relative change in key variables
for f in ["T2M", "WS10M", "PRECTOT"]:
    fig_f = tracker.plot_coefficient_changes(f, change_type="rel")
    fig_f.show()

# Full Stability Report
report = generate_full_report(
    data_path=data_path,
    target_col=target_col,
    feature_cols=feature_cols,
    window_size="40%",
    step_size="30%",
    model=LinearRegression()
)
```

**Using Custom Stability Thresholds:**

The `DistributionDriftAnalyzer` supports custom thresholds for PSI, CSI, and JSD metrics. You can set thresholds in multiple ways:

```python
# Method 1: Set thresholds during initialization
baseline_window = windows[0] if len(windows) > 0 else data.iloc[:len(data)//2]
current_window = windows[1] if len(windows) > 1 else data.iloc[len(data)//2:]

drift_analyzer = DistributionDriftAnalyzer(
    baseline=baseline_window,
    current=current_window,
    psi_threshold=0.15,  # Custom PSI threshold (default: 0.1)
    csi_threshold=0.12,  # Custom CSI threshold (default: 0.1)
    jsd_threshold=0.08   # Custom JSD threshold (default: 0.1)
)

# Get drift summary with custom thresholds
drift_summary = drift_analyzer.drift_summary_all(feature_cols)
print(drift_summary)

# Method 2: Use set_stability_thresholds method to update thresholds
drift_analyzer.set_stability_thresholds(
    psi_threshold=0.2,   # Override PSI threshold
    csi_threshold=0.15,  # Override CSI threshold
    jsd_threshold=0.1    # Override JSD threshold
)

# Get drift summary with updated thresholds
drift_summary_updated = drift_analyzer.drift_summary_all(feature_cols)

# Method 3: Pass thresholds directly to drift_summary_all (overrides for this call only)
drift_summary_override = drift_analyzer.drift_summary_all(
    feature_cols,
    psi_threshold=0.25,  # Override for this call only
    csi_threshold=0.2,   # Override for this call only
    jsd_threshold=0.15   # Override for this call only
)

# Method 4: Use custom thresholds in generate_full_report
report_custom = generate_full_report(
    data_path=data_path,
    target_col=target_col,
    feature_cols=feature_cols,
    window_size="40%",
    step_size="30%",
    model=LinearRegression(),
    psi_threshold=0.15,  # Custom PSI threshold
    csi_threshold=0.12,  # Custom CSI threshold
    jsd_threshold=0.08   # Custom JSD threshold
)
```


### Backtest Overfit Detection

**Summary**: Handles model collapse risk in new regimes.

**Business Impact**: Handles model collapse in new regimes  
**Practical Usage**: Validate collections models against historical vintages.  
**Library Category**: Model Validation & Testing  
**Import Path(s)**: `nimbus_testbench.model_weakness.Backtest_Overfit_Detector`

**Usage Example:**
```python
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from nimbus_testbench.model_weakness.Backtest_Overfit_Detector import BacktestingFramework

# Load Breast Cancer Dataset
data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)
df["Target"] = data.target

# Scale data (important for proper model performance)
X = df.drop(columns=["Target"])
y = df["Target"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Replace data with scaled values
df_scaled = df.copy()
df_scaled[X.columns] = X_scaled

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_scaled, y)

# Configuration for backtesting
config = {
    "score_range": (300, 900),  # Score range for binning
    "score_bins": 5,            # Number of bins
    "base_score": 600,          # Base score
    "pdo": 20                   # Points to double odds
}

# Initialize and run framework
framework = BacktestingFramework(
    model=model,
    data=df_scaled,
    model_type='classification',
    sub_technique='rank_order',  # Options: 'rank_order', 'kfold', etc.
    target_col='Target',
    config=config
)

# Display results
print("\n===== FRAMEWORK OUTPUT =====")
framework.show()

# Display plots
print("\n===== DISPLAYING PLOTS =====")
framework.plot()

# Get results as DataFrame
results_df = framework.table()
print(results_df)
```


### Non-Linearity Detection

**Summary**: Prevents mispricing in derivative models.

**Business Impact**: Prevents mispricing in derivatives  
**Practical Usage**: Validate PD/LTV monotonicity.  
**Library Category**: Model Validation & Testing  
**Import Path(s)**: `nimbus_testbench.model_weakness.non_linearity_checker.non_linearity_detection`

**Usage Example – Classification:**
```python
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from nimbus_testbench.model_weakness.non_linearity_checker.non_linearity_detection import NonLinearityChecker

# Load dataset
breast = load_breast_cancer(as_frame=True)
df_class = breast.frame.copy()
df_class.rename(columns={"target": "Target"}, inplace=True)

# Configuration
class_config = {
    'n_bins': 15,
    'alpha': 0.05,
    'min_data_points': 5,
    'corr_threshold': 0.3,
    'diff_threshold': 0.3
}

# Initialize checker
clf_checker = NonLinearityChecker(
    model=LogisticRegression(max_iter=200),
    data=df_class,
    features=["mean radius"],  # Feature(s) to check
    target_col="Target",
    model_type="classification",
    sub_technique=None,  # None runs all techniques
    config=class_config
)

# Run all checks
clf_checker.run_all()

# Display results table
clf_checker.table()

# Display plots
clf_checker.plot()
```

**Usage Example – Regression:**
```python
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from nimbus_testbench.model_weakness.non_linearity_checker.non_linearity_detection import NonLinearityChecker

# Load dataset
house = fetch_california_housing(as_frame=True)
df_reg = house.frame.copy()
df_reg.rename(columns={"MedHouseVal": "target"}, inplace=True)

# Configuration
reg_config = {
    'smooth_k': 3,
    'alpha': 0.05,
    'min_data_points': 5,
    'corr_threshold': 0.5,
    'diff_threshold': 0.3
}

# Initialize checker
reg_checker = NonLinearityChecker(
    model=LinearRegression(),
    data=df_reg,
    features=["MedInc"],  # Feature(s) to check
    target_col="target",
    model_type="regression",
    sub_technique=None,  # None runs all techniques
    config=reg_config
)

# Run all checks
reg_checker.run_all()

# Display results table
reg_checker.table()

# Display plots
reg_checker.plot()
```


### GenAI Functions

**Summary**: Comprehensive GenAI model monitoring, evaluation, and safety assessment toolkit.

**Business Impact**: Ensures GenAI model reliability, safety, and regulatory compliance  
**Practical Usage**: Monitor LLM performance, detect hallucinations, ensure content safety, and evaluate model outputs across multiple dimensions.  
**Library Category**: GenAI  
**Import Path(s)**: `nimbus_testbench.genai_evalkit`

The GenAI evaluation toolkit provides a comprehensive suite of metrics and tools for assessing generative AI models across multiple dimensions:

#### Tokenizer

- **token_cost_analysis** – Analyze API token usage for cost estimation and optimization.

```python
from genai_evalkit import token_cost_analysis

# Analyze token usage and costs
cost_analysis = token_cost_analysis(text_data, model_name="gpt-4")
print(f"Estimated cost: ${cost_analysis['total_cost']:.4f}")
```

#### Summarization Metrics

- **compute_rouge** – ROUGE score calculation for summarization quality assessment.
- **compute_bleu** – BLEU score calculation for translation and generation quality.
- **compute_bert_score** – BERTScore evaluation using contextual embeddings.
- **compute_meteor_detailed** – METEOR score calculation with detailed alignment analysis.
- **compute_geval** – G-Eval framework for LLM-as-a-judge evaluation.
- **SummacZS** – SUMMAC zero-shot summarization metric.
- **SummacConv** – SUMMAC conversational summarization metric.

```python
from genai_evalkit import compute_rouge, compute_bleu
from genai_evalkit import compute_bert_score, compute_meteor_detailed
from genai_evalkit import compute_geval, SummacZS, SummacConv

# Evaluate summarization quality
rouge_scores = compute_rouge(summaries, references)
bleu_score = compute_bleu(generated_text, reference_text)
bert_score = compute_bert_score(generated_text, reference_text)
```

#### Guardrails

- **AnalyzerEngine** – Advanced PII detection and analysis engine.
- **anonymize** – Automated anonymization of sensitive data in text.
- **detect_offensive_content** – Comprehensive offensive content detection.

```python
from genai_evalkit import AnalyzerEngine, anonymize, detect_offensive_content

# PII Detection and Anonymization
analyzer = AnalyzerEngine()
pii_results = analyzer.analyze(text_with_sensitive_data)
anonymized_text = anonymize(text_with_sensitive_data)

# Offensive Content Detection
offensive_score = detect_offensive_content(user_input_text)
```

#### Biasness Metrics

- **compute_biasness** – Evaluate bias in text or model outputs across demographic dimensions.

```python
from genai_evalkit import compute_biasness

# Analyze bias in model outputs
bias_analysis = compute_biasness(model_responses, demographic_attributes)
```

#### Readability Metrics

- **compute_readability** – Measure text readability using multiple established metrics.

```python
from genai_evalkit import compute_readability

# Assess text readability
readability_score = compute_readability(text_content)
```

#### Drift & Stability Metrics

- **analyze_text_drift** – Analyze distribution drift and stability in text data over time.

```python
from genai_evalkit import analyze_text_drift

# Monitor text distribution changes
drift_results = analyze_text_drift(baseline_text, current_text)
```

#### Embedding Insights

- **EmbeddingInsights** – Perform embedding-based similarity analysis, clustering, and semantic drift detection.

```python
from genai_evalkit import EmbeddingInsights

# Create embedding insights analyzer
insights = EmbeddingInsights()
similarity_scores = insights.compute_similarity(text1, text2)
clusters = insights.cluster_texts(text_collection)
```

#### Hallucination Metrics

- **deberta_hallucination_score** – DeBERTa-based hallucination detection using contradiction analysis.
- **vectara_style_consistency_score** – Vectara-inspired consistency scoring for prompt-response pairs.

```python
from genai_evalkit import deberta_hallucination_score, vectara_style_consistency_score

# Detect hallucinations
hallucination_score = deberta_hallucination_score(prompt, response)
consistency_scores = vectara_style_consistency_score(prompt_response_pairs)
```

**Usage Example - Complete GenAI Evaluation Pipeline:**

```python
from genai_evalkit import (
    compute_rouge, compute_bert_score, AnalyzerEngine, 
    detect_offensive_content, compute_biasness, 
    EmbeddingInsights, deberta_hallucination_score
)

# Comprehensive GenAI model evaluation
def evaluate_genai_model(prompts, responses, references):
    results = {}
    
    # Quality metrics
    results['rouge'] = compute_rouge(responses, references)
    results['bert_score'] = compute_bert_score(responses, references)
    
    # Safety metrics
    analyzer = AnalyzerEngine()
    results['pii_detected'] = [analyzer.analyze(resp) for resp in responses]
    results['offensive_content'] = [detect_offensive_content(resp) for resp in responses]
    
    # Bias analysis
    results['bias_analysis'] = compute_biasness(responses)
    
    # Hallucination detection
    results['hallucination_scores'] = [
        deberta_hallucination_score(prompt, response) 
        for prompt, response in zip(prompts, responses)
    ]
    
    # Semantic analysis
    insights = EmbeddingInsights()
    results['semantic_similarity'] = insights.compute_similarity(
        responses, references
    )
    
    return results
```


---

## Versioning & Support

- Python: 3.9+
- OS: Linux, macOS, Windows
- Semantic versioning: MAJOR.MINOR.PATCH

For issues, open an internal ticket or reach the core team.
