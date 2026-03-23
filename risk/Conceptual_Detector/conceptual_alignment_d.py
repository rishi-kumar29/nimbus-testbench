import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.inspection import PartialDependenceDisplay, permutation_importance, partial_dependence
import shap
from sklearn.linear_model import Lasso
from sklearn.preprocessing import StandardScaler
import warnings
import plotly.io as pio
pio.templates.default = "plotly_white"
warnings.filterwarnings("ignore")
warnings.filterwarnings("ignore",message="X does not have valid feature names",category=UserWarning)
warnings.filterwarnings("ignore",message="X does not have valid feature names, but LogisticRegression was fitted with feature names",category=UserWarning)
warnings.filterwarnings("ignore",message="Glyph .* missing from current font",category=UserWarning)

class ConceptualMisalignmentDetector:
    def __init__(self, data: pd.DataFrame, features=None, target_var: str = None, model=None, expected_sign: str = "positive", method: str = "coeff", obs_index=None):
        self.data = data.copy()
        self.features = features if isinstance(features, list) else [features] if features else list(data.columns.drop(target_var))
        self.target_var = target_var
        self.original_model = model
        self.expected_sign = expected_sign
        self.method = method
        self.obs_index = obs_index

        # Always keep full dataset for background
        self.X_full = self.data[self.features].copy()
        self.y_full = self.data[self.target_var].values if target_var else None

        # If observation specified, store it separately (as DataFrame - important)
        if obs_index is not None:
            self.X = self.data.loc[[obs_index], self.features].copy()
            self.y = self.data.loc[[obs_index], target_var].values if target_var else None
        else:
            self.X = self.X_full.copy()
            self.y = self.y_full.copy()

        # Wrap the model to handle input shaping and predictions
        self.model = self._wrap_model(model)

        # Results cache - SEPARATE results from plotting
        self._results = None
        self._plot_data = None  # Store plot-specific data separately
        self._individual_results = None
        self._multiple_individual_results = None

    def _wrap_model(self, model):
        """
        Wrapper that ensures predict/predict_proba accept DataFrame or ndarray.
        Keeps original_model accessible as model.original_model for calls to sklearn functions.
        """
        class ModelWrapper:
            def __init__(self, original_model, prepare_input):
                self.original_model = original_model
                self.prepare_input = prepare_input

            def predict(self, data):
                input_ = self.prepare_input(data)
                return np.array(self.original_model.predict(input_)).ravel()

            def predict_proba(self, data):
                input_ = self.prepare_input(data)
                try:
                    preds = self.original_model.predict_proba(input_)
                except AttributeError:
                    preds = self.original_model.predict(input_)
                if np.asarray(preds).ndim == 2 and np.asarray(preds).shape[1] == 1:
                    preds = np.asarray(preds).ravel()
                if np.asarray(preds).ndim == 1:
                    # convert single-dim predictions to two-column probability-like array
                    return np.column_stack([1 - np.asarray(preds), np.asarray(preds)])
                return preds

        if model is None:
            return None
        return ModelWrapper(model, self._prepare_input)

    def _prepare_input(self, data):
        """
        Ensure model receives ndarray input if original_model expects that.
        But we keep DataFrame available for PDP calls (we pass DataFrame separately).
        """
        if isinstance(data, pd.DataFrame):
            return data.values
        return data

    def _use_scope(self):
        """Return (X, y) based on obs_index flag."""
        if self.obs_index is not None:
            return self.X, self.y
        return self.X_full, self.y_full

    def _predict(self, data):
        """
        Predict using the wrapped model. Accepts DataFrame or ndarray.
        Returns 1-d array of predictions or probabilities (positive-class if available).
        """
        if self.model is None:
            raise ValueError("No model provided to predict with.")
        try:
            return self.model.predict_proba(data)[:, 1]
        except Exception:
            return self.model.predict(data)

    @property
    def table(self) -> pd.DataFrame:
        """Get results in clean matrix format like Modeva"""
        if self._results is None:
            self._compute_results_only()
        
        # Return the results in the desired matrix format
        return self._format_results_as_matrix()

    def _format_results_as_matrix(self):
        """Format results as clean Modeva-style table"""
        if self._results is None:
            return pd.DataFrame()
            
        df = self._results.copy()
        
        # Determine the value column name
        value_col = None
        priority_cols = [
            "Value", "Coefficient", "Mean_SHAP", "Slope", "Correlation",
            "Permutation_Importance", "LIME_Coefficient", "Effect", "ICE_Slope"
        ]
        for col in priority_cols:
            if col in df.columns:
                value_col = col
                break
        if value_col is None:
            numeric_cols = df.select_dtypes(include="number").columns
            value_col = numeric_cols[0] if len(numeric_cols) > 0 else "Value"

        # Create clean Modeva-style output
        result_data = []
        for _, row in df.iterrows():
            result_data.append({
                'Feature': row['Feature'],
                'Value': f"{row[value_col]:.6f}",
                'Sign': row['Sign'],
                'Alignment': 'Aligned' if row['Aligned'] else 'Misaligned'
            })
        
        result_df = pd.DataFrame(result_data)
        
        # Sort by absolute value for better visualization
        result_df = result_df.reindex(
            df[value_col].abs().sort_values(ascending=False).index
        )
        result_df = result_df.reset_index(drop=True)
        
        return result_df

    def plot(self):
        """Generate plot only - uses cached results or computes if needed"""
        if self._results is None:
            self._compute_results_only()
        
        # Generate plot using the cached results
        self._generate_plot_from_results()

    def _compute_results_only(self):
        """Compute only the results without generating plots"""
        # This will set self._results but not create any plots
        self._run_compute_only()

    def _generate_plot_from_results(self):
        """Generate plots from already computed results"""
        if self._results is None:
            raise ValueError("No results available. Call table property first or run plot().")
        
        # Reuse the existing plot logic but separate from computation
        self._run_plot_only()

    @staticmethod
    def eda_style():
        return dict(
            paper_bgcolor="white",
            plot_bgcolor="white",
            margin=dict(l=60, r=40, t=60, b=60),
            font=dict(family="Arial, sans-serif", size=12, color="black"),
            xaxis=dict(
                showgrid=True,
                gridcolor="lightgray",
                zeroline=False,
                showline=True,
                linecolor="gray",
                mirror=True
            ),
            yaxis=dict(
                showgrid=True,
                gridcolor="lightgray",
                zeroline=False,
                showline=True,
                linecolor="gray",
                mirror=True
            ),
            legend=dict(
                bgcolor="rgba(255,255,255,0.8)",
                bordercolor="gray",
                borderwidth=1
            ),
            shapes=[]
        )

    def _run_compute_only(self):
        """Core computation logic without plotting"""
        import numpy as np
        import pandas as pd 

        method = self.method
        results = []

        # Select data scope (either full or single observation)
        X_scope, y_scope = self._use_scope()

        # Generate predictions accordingly
        if self.original_model is not None:
            preds = self._predict(X_scope)
        elif self.target_var:
            preds = y_scope
        else:
            raise ValueError("Need target_var or model predictions.")

        # ------------------------
        # 1. Coefficient Method
        # ------------------------
        if method == "coeff":
            if not hasattr(self.original_model, "coef_"):
                raise ValueError("Model must have coefficients for coeff method.")

            for i, feature in enumerate(self.features):
                coef = float(np.ravel(self.original_model.coef_)[i])
                sign = self._sign_label(coef)
                aligned = sign == self.expected_sign
                results.append({
                    "Feature": feature, "Value": coef,
                    "Sign": sign, "Expected": self.expected_sign, "Aligned": aligned
                })

            self._results = pd.DataFrame(results)
            return

        # ------------------------
        # 2. SHAP Method
        # ------------------------
        elif method == "shap":
            X_bg = self.X_full
            X_eval = X_scope

            def raw_predict(X):
                try:
                    if isinstance(X, pd.DataFrame):
                        arr = X.values
                    else:
                        arr = X
                    if hasattr(self.original_model, "predict_proba"):
                        preds = self.original_model.predict_proba(arr)
                        if preds.ndim == 2 and preds.shape[1] >= 2:
                            return preds[:, 1]
                        return preds.ravel()
                    return np.array(self.original_model.predict(arr)).ravel()
                except Exception:
                    return np.array(self.original_model.predict(X)).ravel()

            explainer = shap.Explainer(raw_predict, X_bg)
            shap_values = explainer(X_eval)

            if self.obs_index is not None:
                if hasattr(shap_values, "values"):
                    values = shap_values.values[0]
                else:
                    values = np.array(shap_values)[0]
            else:
                if hasattr(shap_values, "values"):
                    values = np.mean(shap_values.values, axis=0)
                else:
                    values = np.mean(np.array(shap_values), axis=0)

            for i, feature in enumerate(self.features):
                mean_val = float(values[i]) if np.ndim(values) > 0 else float(values)
                sign = self._sign_label(mean_val)
                aligned = sign == self.expected_sign
                results.append({
                    "Feature": feature, "Mean_SHAP": mean_val,
                    "Sign": sign, "Expected": self.expected_sign, "Aligned": aligned
                })

            self._results = pd.DataFrame(results)
            return

        # ------------------------
        # 3. PDP Method
        # ------------------------
        elif method == "pdp":
            from sklearn.inspection import partial_dependence

            for feature in self.features:
                grid_vals = np.array([])
                pdp_vals = np.array([])

                try:
                    pd_result = partial_dependence(self.model, self.X_full, [feature], kind="average", grid_resolution=50)
                    if "values" in pd_result:
                        grid_vals = np.asarray(pd_result["values"][0]).flatten()
                        pdp_vals = np.asarray(pd_result["average"][0]).flatten()
                    else:
                        grid_vals = np.asarray(pd_result.get("grid_values", [])).flatten()
                        pdp_vals = np.asarray(pd_result.get("average", [])).flatten()
                except Exception:
                    try:
                        pd_result = self._custom_partial_dependence(self.model, self.X_full, feature, predict_fn=self._predict)
                        grid_vals = np.asarray(pd_result.get("grid_values", [])).flatten()
                        pdp_vals = np.asarray(pd_result.get("average", [])).flatten()
                    except Exception:
                        grid_vals = np.array([])
                        pdp_vals = np.array([])

                if grid_vals.size == 0 or pdp_vals.size == 0:
                    try:
                        fmin = float(self.X_full[feature].min())
                        fmax = float(self.X_full[feature].max())
                        grid_vals = np.linspace(fmin, fmax, 50)
                        pdp_vals = []
                        for v in grid_vals:
                            X_temp = self.X_full.copy()
                            X_temp[feature] = v
                            pdp_vals.append(np.mean(self._predict(X_temp)))
                        pdp_vals = np.asarray(pdp_vals)
                    except Exception:
                        continue

                try:
                    slope = float(np.polyfit(grid_vals.astype(float), pdp_vals.astype(float), 1)[0])
                except Exception:
                    slope = 0.0
                sign = self._sign_label(slope)
                aligned = sign == self.expected_sign

                results.append({
                    "Feature": feature,
                    #"Slope": slope,
                    "Value": slope,
                    "Sign": sign,
                    "Expected": self.expected_sign,
                    "Aligned": aligned
                })

            self._results = pd.DataFrame(results)
            return

        # ------------------------
        # 4. Correlation Method
        # ------------------------
        elif method == "correlation":
            if self.obs_index is not None:
                X_corr = self.X_full
                preds_corr = self._predict(X_corr)
            else:
                X_corr = X_scope
                preds_corr = preds

            for feature in self.features:
                try:
                    corr = np.corrcoef(X_corr[feature], preds_corr)[0, 1]
                    if np.isnan(corr):
                        corr = 0.0
                except Exception:
                    corr = 0.0

                sign = self._sign_label(corr)
                aligned = sign == self.expected_sign
                results.append({
                    "Feature": feature, "Correlation": corr,
                    "Sign": sign, "Expected": self.expected_sign, "Aligned": aligned
                })
            self._results = pd.DataFrame(results)
            return

        # ------------------------
        # 5. Permutation Importance
        # ------------------------
        elif method == "permutation":
            if self.y_full is None:
                raise ValueError("Permutation importance requires target variable.")

            estimator = self.original_model if self.original_model is not None else self.model
            results = []

            if self.obs_index is not None:
                obs_data = self.X.copy()
                for feature in self.features:
                    local_effect = self._get_permutation_effect(obs_data, feature)
                    sign = self._sign_label(local_effect)
                    aligned = sign == self.expected_sign
                    results.append({
                        "Feature": feature,
                        "Permutation_Importance": local_effect,
                        "Effect": local_effect,
                        "Sign": sign,
                        "Expected": self.expected_sign,
                        "Aligned": aligned
                    })
                self._results = pd.DataFrame(results)
                
                if self.obs_index is not None:
                    self._individual_results = None
                    self._analyze_individual_observations()
                return

            # Global mode
            X_perm = X_scope
            y_perm = y_scope
            perm = permutation_importance(
                estimator,
                X_perm,
                y_perm,
                scoring="roc_auc",
                n_repeats=10,
                random_state=42,
            )
            for i, feature in enumerate(self.features):
                mean_imp = float(perm.importances_mean[i])
                sign = self._sign_label(mean_imp)
                aligned = sign == self.expected_sign
                results.append({
                    "Feature": feature,
                    "Permutation_Importance": mean_imp,
                    "Effect": mean_imp,
                    "Sign": sign,
                    "Expected": self.expected_sign,
                    "Aligned": aligned
                })
            self._results = pd.DataFrame(results)
            if self.obs_index is not None:
                self._individual_results = None
                self._analyze_individual_observations()
            return

        # ------------------------
        # 6. ALE Method
        # ------------------------
        elif method == "ale":
            for feature in self.features:
                ale_result = self._compute_ale(feature, bins=50)
                grid_vals = ale_result["grid_values"]
                ale_vals = ale_result["ale"]

                slope = np.polyfit(grid_vals, ale_vals, 1)[0]
                sign = self._sign_label(slope)
                aligned = sign == self.expected_sign

                results.append({
                    "Feature": feature,
                    #"Slope": slope,
                    "Value": slope,
                    "Sign": sign,
                    "Expected": self.expected_sign,
                    "Aligned": aligned
                })

            self._results = pd.DataFrame(results)
            return

        # ------------------------
        # 7. LIME Method
        # ------------------------
        elif method == "lime":
            lime_coefs = self._compute_lime(num_instances=10, num_samples=1000, alpha=0.001)
            for i, feature in enumerate(self.features):
                coef = float(lime_coefs[i]) if i < len(lime_coefs) else 0.0
                sign = self._sign_label(coef)
                aligned = sign == self.expected_sign
                results.append({"Feature": feature, "LIME_Coefficient": coef,
                                "Sign": sign, "Expected": self.expected_sign, "Aligned": aligned})
            self._results = pd.DataFrame(results)
            return

        # ------------------------
        # 8. ICE Methods (ice, cice, dice) - CORRECTED IMPLEMENTATION
        # ------------------------
        elif method in ["ice", "cice", "dice"]:
            for feature in self.features:
                if self.obs_index is not None:
                    # Individual observation analysis
                    if method == "cice":
                        ice_result = self._compute_ice_single_observation(feature, centered=True)
                    elif method == "dice":
                        ice_result = self._compute_ice_derivative_single(feature)
                    else:  # Standard ICE
                        ice_result = self._compute_ice_single_observation(feature, centered=False)
                    
                    if ice_result is not None:
                        slope = ice_result["slope"]
                    else:
                        slope = self._compute_fallback_slope(feature)
                else:
                    # Global analysis
                    if method == "cice":
                        ice_result = self._compute_ice_centered(feature)
                    elif method == "dice":
                        ice_result = self._compute_ice_derivative(feature)
                    else:  # Standard ICE
                        ice_result = self._compute_ice_standard(feature)
                    
                    if ice_result is not None:
                        slope = self._compute_ice_slope(ice_result)
                    else:
                        slope = self._compute_fallback_slope(feature)
                
                # Compute heterogeneity for global analysis
                heterogeneity = self._compute_ice_heterogeneity(ice_result) if ice_result else 0.0
                
                sign = self._sign_label(slope)
                aligned = sign == self.expected_sign

                results.append({
                    "Feature": feature,
                    "Value": slope,
                    "Heterogeneity": heterogeneity,
                    "Sign": sign,
                    "Expected": self.expected_sign,
                    "Aligned": aligned
                })

            self._results = pd.DataFrame(results)
            return

        else:
            raise ValueError("method must be 'coeff', 'shap', 'pdp', 'correlation','ale','lime','permutation','ice','cice', or 'dice'.")

    def _run_plot_only(self):
        """Generate plots from already computed results - FIXED ICE PLOTTING"""
        if self._results is None:
            raise ValueError("No results available. Compute results first.")
            
        df = self._results.copy()
        
        # Observation-level plotting
        if self.obs_index is not None:
            if "Feature" not in df.columns or "Sign" not in df.columns:
                print("Observation-level data not found or method unsupported.")
                return

            # Special handling for PDP, ALE, and ICE methods
            if self.method in ["pdp", "ale", "ice", "cice", "dice"]:
                self._plot_curve_methods_individual(df)
                return

            # Default bar plot for other methods
            self._plot_observation_bar(df)
            return
        
        # Full-data mode plotting
        if self.method in ["pdp", "ale", "ice", "cice", "dice"]:
            self._plot_curve_methods_global(df)
        else:
            self._plot_full_data(df)

    def _plot_curve_methods_individual(self, df):
        """Plot curves for individual observation - FIXED ICE PLOTTING"""
        import plotly.graph_objects as go
        
        for _, row in df.iterrows():
            feature = row["Feature"]
            slope = row["Value"]
            sign = row["Sign"]
            aligned = row["Aligned"]
            status_text = "Aligned" if aligned else "Misaligned"

            if self.method == "pdp":
                pd_result = self._custom_partial_dependence(
                    self.model, self.X_full, feature, predict_fn=self._predict
                )
                x_vals, y_vals = pd_result["grid_values"], pd_result["average"]
                y_label = "Partial Dependence"
                title_prefix = "PDP"
                color = "green" if aligned else "red"
                
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=x_vals, y=y_vals, mode="lines", line=dict(color=color, width=2),
                    name=f"{feature} ({status_text})"
                ))
                
            elif self.method == "ale":
                ale_result = self._compute_ale(feature, bins=50)
                x_vals, y_vals = ale_result["grid_values"], ale_result["ale"]
                y_label = "Accumulated Local Effect"
                title_prefix = "ALE"
                color = "green" if aligned else "red"
                
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=x_vals, y=y_vals, mode="lines", line=dict(color=color, width=2),
                    name=f"{feature} ({status_text})"
                ))
                
            else:  # ICE methods - CORRECTED PLOTTING
                # Compute ICE result for plotting
                if self.method == "dice":
                    ice_result = self._compute_ice_derivative_single(feature)
                    y_label = "Derivative"
                elif self.method == "cice":
                    ice_result = self._compute_ice_single_observation(feature, centered=True)
                    y_label = "Prediction Difference"
                else:
                    ice_result = self._compute_ice_single_observation(feature, centered=False)
                    y_label = "Prediction"
                
                if ice_result is None:
                    continue
                
                grid_values = ice_result["grid_values"]
                ice_values = ice_result["ice_values"]

                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=grid_values,
                    y=ice_values,
                    mode='lines',
                    line=dict(width=3, color='blue'),  # Individual ICE curve in blue
                    name=f'Observation {self.obs_index}'
                ))

                # Add zero line for cice/dice
                if self.method in ["cice", "dice"]:
                    fig.add_hline(y=0, line=dict(color='black', dash='dash'))

                # Mark actual feature value with red dashed vline
                actual_value = float(self.X[feature].iloc[0])
                fig.add_vline(x=actual_value, line=dict(color='red', dash='dash'))
                title_prefix = self.method.upper()

            # Common layout updates
            fig.update_layout(
                title=f"{title_prefix} - {feature} (Obs {self.obs_index})<br>Slope: {slope:.4f}, Sign: {sign} ({status_text})",
                xaxis_title=feature,
                yaxis_title=y_label,
                template="plotly_white",
                height=500,
                showlegend=True,
                font=dict(size=12)
            )
            fig.update_layout(**self.eda_style())
            fig.show()

    def _plot_curve_methods_global(self, df):
        """Plot curves for global analysis - FIXED ICE PLOTTING"""
        import plotly.graph_objects as go
        
        for _, row in df.iterrows():
            feature = row["Feature"]
            slope = row["Value"]
            sign = row["Sign"]
            aligned = row["Aligned"]
            status_text = "Aligned" if aligned else "Misaligned"

            if self.method == "pdp":
                pd_result = self._custom_partial_dependence(
                    self.model, self.X_full, feature, predict_fn=self._predict
                )
                x_vals, y_vals = pd_result["grid_values"], pd_result["average"]
                y_label = "Partial Dependence"
                title_prefix = "PDP"
                color = "green" if aligned else "red"
                
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=x_vals, y=y_vals, mode="lines", line=dict(color=color, width=2),
                    name=f"{feature} ({status_text})"
                ))
                
            elif self.method == "ale":
                ale_result = self._compute_ale(feature, bins=50)
                x_vals, y_vals = ale_result["grid_values"], ale_result["ale"]
                y_label = "Accumulated Local Effect"
                title_prefix = "ALE"
                color = "green" if aligned else "red"
                
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=x_vals, y=y_vals, mode="lines", line=dict(color=color, width=2),
                    name=f"{feature} ({status_text})"
                ))
                
            else:  # ICE methods - CORRECTED PLOTTING
                # Compute ICE result for plotting
                if self.method == "dice":
                    ice_result = self._compute_ice_derivative(feature)
                    y_label = "Derivative"
                elif self.method == "cice":
                    ice_result = self._compute_ice_centered(feature)
                    y_label = "Prediction Difference"
                else:
                    ice_result = self._compute_ice_standard(feature)
                    y_label = "Prediction"
                
                if ice_result is None:
                    continue
                
                grid_values = ice_result["grid_values"]
                ice_values = ice_result["ice_values"]

                if len(ice_values) == 0:
                    continue

                fig = go.Figure()

                # Plot subset of individual curves in lightblue (max 30, random)
                max_curves = 30
                n_curves = min(len(ice_values), max_curves)
                indices = np.random.choice(len(ice_values), n_curves, replace=False)
                for i, idx in enumerate(indices):
                    fig.add_trace(go.Scatter(
                        x=grid_values,
                        y=ice_values[idx],
                        mode='lines',
                        line=dict(width=1, color='lightblue'),
                        opacity=0.5,
                        showlegend=False,
                        name=f'{self.method.upper()} {i}'
                    ))

                # Plot average in thick red
                avg_curve = np.mean(ice_values, axis=0)
                fig.add_trace(go.Scatter(
                    x=grid_values,
                    y=avg_curve,
                    mode='lines',
                    line=dict(width=3, color='red'),  # Always red (reference)
                    name='Average Curve'
                ))

                # Add zero line for cice/dice
                if self.method in ["cice", "dice"]:
                    fig.add_hline(y=0, line=dict(color='black', dash='dash'))
                title_prefix = self.method.upper()

            # Common layout updates
            fig.update_layout(
                title=f"{title_prefix} - {feature} ({status_text})<br>Slope: {slope:.4f}, Sign: {sign}",
                xaxis_title=feature,
                yaxis_title=y_label,
                template="plotly_white",
                height=500,
                showlegend=True,
                font=dict(size=12)
            )
            fig.update_layout(**self.eda_style())
            fig.show()

    def _plot_observation_bar(self, df):
        """Plot observation-level bar chart"""
        import plotly.graph_objects as go
        
        df["Color"] = df["Aligned"].map({True: "green", False: "red"})

        aligned_count = df["Aligned"].sum()
        misaligned_count = len(df) - aligned_count
        obs_status = "Aligned" if aligned_count >= misaligned_count else "Misaligned"

        # Determine value column
        val_col = None
        priority_cols = [
            "Permutation_Importance", "Shap_Value", "SHAP_Value",
            "LIME_Coefficient", "Slope", "Effect", "Value", "Impact",
            "Mean_SHAP", "Correlation", "Coefficient", "ICE_Slope"
        ]
        for c in priority_cols:
            if c in df.columns:
                val_col = c
                break
        if val_col is None:
            num_cols = df.select_dtypes(include="number").columns
            if len(num_cols) > 0:
                val_col = num_cols[0]

        fig = go.Figure()
        fig.add_trace(go.Bar(
            y=df["Feature"],
            x=df[val_col],
            orientation="h",
            marker=dict(color=df["Color"]),
        ))
        fig.add_vline(x=0, line=dict(color="black", dash="dash"))
        fig.update_layout(
            title=f"Observation {self.obs_index} — {obs_status}",
            xaxis_title=val_col,
            yaxis_title="Feature",
            height=max(400, 40 * len(df)),
            template="plotly_white",
        )
        fig.update_layout(**self.eda_style())
        fig.show()

    def _plot_full_data(self, df):
        """Plot full-data mode charts"""
        import plotly.graph_objects as go
        
        # Determine value column and labels
        val_col = None
        for col in df.columns:
            if col not in ["Feature", "Sign", "Aligned", "Expected"] and df[col].dtype in ['float64', 'float32', 'int64', 'int32']:
                val_col = col
                break
        
        if val_col is None:
            print("No suitable numeric column found for plotting")
            return

        colors = ["green" if aligned else "red" for aligned in df["Aligned"]]
        
        fig = go.Figure(go.Bar(
            y=df["Feature"],
            x=df[val_col],
            orientation='h',
            marker_color=colors
        ))
        fig.add_vline(x=0, line=dict(color="black", dash="dash"))
        fig.update_layout(
            title=f"{self.method.upper()} Method: Green=Aligned, Red=Misaligned",
            xaxis_title=val_col,
            yaxis_title="Feature",
            height=max(400, 40 * len(df)),
            template="plotly_white"
        )
        fig.update_layout(**self.eda_style())
        fig.show()

    # ==========================================================
    # ICE METHOD IMPLEMENTATION - CORRECTED
    # ==========================================================

    def _compute_ice_single_observation(self, feature, grid_resolution=20, centered=False):
        """
        Compute ICE for a single observation - CORRECTED
        """
        try:
            if self.obs_index is None:
                return None
                
            # Get the specific observation
            obs_data = self.X.copy()
            actual_value = float(obs_data[feature].iloc[0])
            
            # Create grid of feature values using full data range
            feature_min = float(self.X_full[feature].min())
            feature_max = float(self.X_full[feature].max())
            grid_values = np.linspace(feature_min, feature_max, grid_resolution)
            
            ice_values = []
            
            for grid_val in grid_values:
                try:
                    # Replace feature value with grid value
                    temp_data = obs_data.copy()
                    temp_data[feature] = grid_val
                    
                    # Get prediction
                    pred = self._predict(temp_data)
                    
                    if isinstance(pred, (np.ndarray, list)):
                        if len(pred) > 0:
                            pred_value = float(pred[0])
                        else:
                            pred_value = 0.0
                    else:
                        pred_value = float(pred)
                        
                    ice_values.append(pred_value)
                    
                except Exception as e:
                    ice_values.append(0.0)
            
            ice_values = np.array(ice_values)
            
            # Center ICE curve if requested (c-ICE)
            if centered and len(ice_values) > 0:
                anchor_point = 0  # Anchor at minimum feature value
                try:
                    anchor_prediction = ice_values[anchor_point]
                    ice_values = ice_values - anchor_prediction
                except:
                    pass
            
            # Compute slope for this single observation
            if len(grid_values) >= 2 and len(ice_values) == len(grid_values):
                try:
                    # Use linear regression to get slope
                    slope = np.polyfit(grid_values, ice_values, 1)[0]
                except:
                    slope = 0.0
            else:
                slope = 0.0
            
            return {
                "grid_values": grid_values,
                "ice_values": ice_values,
                "feature": feature,
                "slope": slope,
                "type": "centered" if centered else "standard"
            }
            
        except Exception as e:
            print(f"Error computing ICE for single observation {self.obs_index}, feature {feature}: {e}")
            return None

    def _compute_ice_derivative_single(self, feature, grid_resolution=20):
        """
        Compute derivative ICE for a single observation
        """
        try:
            # First compute standard ICE
            ice_result = self._compute_ice_single_observation(feature, grid_resolution, centered=False)
            if ice_result is None:
                return None
            
            grid_values = ice_result["grid_values"]
            ice_values = ice_result["ice_values"]
            
            # Compute derivatives
            derivative_values = []
            
            for j in range(len(grid_values)):
                if j == 0:
                    # Forward difference at start
                    if len(grid_values) > 1:
                        derivative = (ice_values[1] - ice_values[0]) / (grid_values[1] - grid_values[0])
                    else:
                        derivative = 0.0
                elif j == len(grid_values) - 1:
                    # Backward difference at end
                    derivative = (ice_values[j] - ice_values[j-1]) / (grid_values[j] - grid_values[j-1])
                else:
                    # Central difference for interior points
                    derivative = (ice_values[j+1] - ice_values[j-1]) / (grid_values[j+1] - grid_values[j-1])
                
                derivative_values.append(derivative)
            
            # Use mean derivative as slope
            slope = np.mean(derivative_values) if derivative_values else 0.0
            
            return {
                "grid_values": grid_values,
                "ice_values": np.array(derivative_values),
                "feature": feature,
                "slope": slope,
                "type": "derivative"
            }
            
        except Exception as e:
            print(f"Error computing derivative ICE for single observation: {e}")
            return None

    def _compute_ice_standard(self, feature, grid_resolution=30, X_data=None):
        """Compute standard ICE values for global analysis"""
        return self._compute_ice(feature, grid_resolution, centered=False, X_data=X_data)

    def _compute_ice_centered(self, feature, grid_resolution=30, X_data=None):
        """Compute centered ICE (cICE) values for global analysis"""
        return self._compute_ice(feature, grid_resolution, centered=True, X_data=X_data)

    def _compute_ice_derivative(self, feature, grid_resolution=30, X_data=None):
        """Compute derivative ICE (dICE) values for global analysis"""
        try:
            # First compute standard ICE
            ice_result = self._compute_ice(feature, grid_resolution, centered=False, X_data=X_data)
            if ice_result is None or len(ice_result["ice_values"]) == 0:
                return None
            
            grid_values = ice_result["grid_values"]
            ice_values = ice_result["ice_values"]
            
            # Compute derivatives for each ICE curve
            derivative_values = []
            
            for i in range(len(ice_values)):
                curve_derivatives = []
                for j in range(len(grid_values)):
                    if j == 0:
                        # Forward difference at start
                        if len(grid_values) > 1:
                            derivative = (ice_values[i][1] - ice_values[i][0]) / (grid_values[1] - grid_values[0])
                        else:
                            derivative = 0.0
                    elif j == len(grid_values) - 1:
                        # Backward difference at end
                        derivative = (ice_values[i][j] - ice_values[i][j-1]) / (grid_values[j] - grid_values[j-1])
                    else:
                        # Central difference for interior points
                        derivative = (ice_values[i][j+1] - ice_values[i][j-1]) / (grid_values[j+1] - grid_values[j-1])
                    
                    curve_derivatives.append(derivative)
                
                derivative_values.append(curve_derivatives)
            
            return {
                "grid_values": grid_values,
                "ice_values": np.array(derivative_values),
                "feature": feature,
                "instance_indices": ice_result.get("instance_indices", []),
                "type": "derivative"
            }
            
        except Exception as e:
            print(f"Error computing derivative ICE for {feature}: {e}")
            return None

    def _compute_ice(self, feature, grid_resolution=30, centered=False, X_data=None):
        """
        Base ICE computation method for global analysis
        """
        try:
            if X_data is None:
                X_data = self.X_full
            
            # Create grid of feature values
            feature_min = float(X_data[feature].min())
            feature_max = float(X_data[feature].max())
            grid_values = np.linspace(feature_min, feature_max, grid_resolution)
            
            ice_values = []
            valid_indices = []
            
            # Use a subset of data for faster computation
            n_instances = min(50, len(X_data))
            sample_indices = np.random.choice(len(X_data), n_instances, replace=False)
            X_sample = X_data.iloc[sample_indices].copy()
            
            for idx in range(len(X_sample)):
                obs_data = X_sample.iloc[[idx]].copy()
                obs_predictions = []
                
                for grid_val in grid_values:
                    try:
                        # Replace feature value with grid value
                        temp_data = obs_data.copy()
                        temp_data[feature] = grid_val
                        
                        # Get prediction
                        pred = self._predict(temp_data)
                        
                        if isinstance(pred, (np.ndarray, list)):
                            if len(pred) > 0:
                                pred_value = float(pred[0])
                            else:
                                pred_value = 0.0
                        else:
                            pred_value = float(pred)
                            
                        obs_predictions.append(pred_value)
                        
                    except Exception as e:
                        obs_predictions.append(0.0)
                
                if len(obs_predictions) == len(grid_values):
                    ice_values.append(obs_predictions)
                    valid_indices.append(sample_indices[idx])
            
            if not ice_values:
                return None
            
            ice_values = np.array(ice_values)
            
            # Center ICE curves if requested (c-ICE)
            if centered and len(ice_values) > 0:
                anchor_point = 0  # Anchor at minimum feature value
                try:
                    anchor_predictions = ice_values[:, anchor_point].reshape(-1, 1)
                    ice_values = ice_values - anchor_predictions
                except:
                    pass
            
            return {
                "grid_values": grid_values,
                "ice_values": ice_values,
                "feature": feature,
                "instance_indices": valid_indices,
                "type": "centered" if centered else "standard"
            }
            
        except Exception as e:
            return None

    def _compute_ice_slope(self, ice_result):
        """
        Compute average slope of ICE curves
        """
        if ice_result is None or len(ice_result["ice_values"]) == 0:
            return 0.0
        
        grid_values = ice_result["grid_values"]
        ice_values = ice_result["ice_values"]
        
        slopes = []
        
        for i in range(len(ice_values)):
            if len(grid_values) >= 2:
                try:
                    # For derivative ICE, use mean of derivatives as slope
                    if ice_result.get("type") == "derivative":
                        slope = np.mean(ice_values[i])
                    else:
                        # For standard/centered ICE, compute linear slope
                        curve_range = np.max(ice_values[i]) - np.min(ice_values[i])
                        if curve_range > 0.001:  # Only consider curves with meaningful variation
                            slope = np.polyfit(grid_values, ice_values[i], 1)[0]
                        else:
                            slope = 0.0
                    
                    slopes.append(slope)
                except:
                    continue
        
        if not slopes:
            # Fallback for derivative ICE
            if ice_result.get("type") == "derivative":
                return float(np.mean(ice_values)) if len(ice_values) > 0 else 0.0
            return 0.0
        
        return float(np.mean(slopes))

    def _compute_ice_heterogeneity(self, ice_result):
        """
        Compute heterogeneity measure of ICE curves
        """
        if ice_result is None or len(ice_result["ice_values"]) == 0:
            return 0.0
        
        ice_values = ice_result["ice_values"]
        
        try:
            # For derivative ICE, compute heterogeneity of derivatives
            if ice_result.get("type") == "derivative":
                # Compute standard deviation of derivatives across instances
                std_derivatives = np.std(ice_values, axis=0)
                return float(np.mean(std_derivatives))
            else:
                # For standard/centered ICE, compute standard deviation of curves
                std_across_curves = np.std(ice_values, axis=0)
                return float(np.mean(std_across_curves))
        except:
            return 0.0

    def _compute_fallback_slope(self, feature):
        """Fallback method when ICE computation fails"""
        try:
            predictions = self._predict(self.X_full)
            if len(predictions) == len(self.X_full):
                correlation = np.corrcoef(self.X_full[feature], predictions)[0, 1]
                return correlation if not np.isnan(correlation) else 0.0
            else:
                return 0.0
        except:
            return 0.0

    # ==========================================================
    # ALL EXISTING UTILITY METHODS 
    # ==========================================================

    @staticmethod
    def _sign_label(val: float) -> str:
        if val > 0:
            return "positive"
        elif val < 0:
            return "negative"
        return "none"

    @staticmethod
    def _bar_plot(labels, values, title, xlabel, expected_sign):
        import plotly.graph_objects as go
        def plot_func():
            colors = ["green" if (v > 0 and expected_sign == "positive") or
                                 (v < 0 and expected_sign == "negative") else "red"
                      for v in values]
            fig = go.Figure(go.Bar(
                y=labels,
                x=values,
                orientation='h',
                marker_color=colors
            ))
            fig.add_vline(x=0, line=dict(color="black", dash="dash"))
            fig.update_layout(
                title=title,
                xaxis_title=xlabel,
                yaxis_title="",
                height=max(400, 40 * len(labels)),
                template="plotly_white"
            )
            fig.update_layout(**self.eda_style())
            fig.show()

        return plot_func

    def _plot_bar(self, labels, values, title, xlabel, signs=None):
        if signs is not None:
            colors = ["green" if s == self.expected_sign else "red" for s in signs]
        else:
            colors = ["green" if self._sign_label(v) == self.expected_sign else "red" for v in values]

        import plotly.graph_objects as go

        fig = go.Figure(go.Bar(
            y=labels,
            x=values,
            orientation='h',
            marker_color=colors
        ))
        fig.add_vline(x=0, line=dict(color="black", dash="dash"))
        fig.update_layout(
            title=title,
            xaxis_title=xlabel,
            yaxis_title="",
            height=max(400, 40 * len(labels)),
            template="plotly_white"
        )
        fig.update_layout(**self.eda_style())
        fig.show()

    @staticmethod
    def _custom_partial_dependence(model, X: pd.DataFrame, feature: str, grid_resolution: int = 50, predict_fn=None):
        """
        Fallback PDP calculation for unsupported models. Works with DataFrame X and a predict_fn that accepts DataFrame.
        """
        grid = np.linspace(X[feature].min(), X[feature].max(), grid_resolution)
        avg_preds = []
        X_temp = X.copy()
        for val in grid:
            X_temp[feature] = val
            preds = predict_fn(X_temp)
            avg_preds.append(np.mean(preds))
        return {"grid_values": grid, "average": np.array(avg_preds)}

    def _compute_ale(self, feature, bins=50):
        """Compute one-way ALE for a single feature using full dataset for readability."""
        X_ale = self.X_full

        sorted_idx = np.argsort(X_ale[feature])
        x = X_ale[feature].iloc[sorted_idx].values
        X_temp = X_ale.iloc[sorted_idx].copy()

        quantiles = np.linspace(0, 1, bins + 1)
        bin_edges = np.quantile(x, quantiles)
        # Ensure exact min and max
        bin_edges[0], bin_edges[-1] = x.min(), x.max()

        local_effects = []
        bin_counts = []
        for k in range(bins):
            mask = (x >= bin_edges[k]) & (x <= bin_edges[k + 1])
            if np.sum(mask) == 0:
                local_effects.append(0)
                bin_counts.append(0)
                continue

            X_low = X_temp.copy()
            X_high = X_temp.copy()
            X_low[feature] = bin_edges[k]
            X_high[feature] = bin_edges[k + 1]

            pred_low = self._predict(X_low[mask])
            pred_high = self._predict(X_high[mask])

            local_effect = np.mean(pred_high - pred_low)
            local_effects.append(local_effect)
            bin_counts.append(np.sum(mask))

        uncentered_ale = np.zeros(bins + 1)
        for k in range(bins):
            uncentered_ale[k + 1] = uncentered_ale[k] + local_effects[k]

        # Weight by counts to compute mean for centering
        bin_counts_arr = np.array(bin_counts, dtype=float)
        if bin_counts_arr.sum() == 0:
            # all zero -> return zeros
            centered_ale = uncentered_ale
        else:
            weights = bin_counts_arr / np.sum(bin_counts_arr)
            mean_effect = np.sum(uncentered_ale[1:] * weights)
            centered_ale = uncentered_ale - mean_effect

        return {"grid_values": bin_edges, "ale": centered_ale}

    def _compute_ale_single(self, feature, bins=50):
        """Compute ALE specifically for a single observation by sweeping that feature across a grid."""
        single_obs = self.X.iloc[0].copy()
        actual_value = single_obs[feature]

        feature_min = self.X_full[feature].min()
        feature_max = self.X_full[feature].max()

        # Create smooth grid across data range
        grid_vals = np.linspace(feature_min, feature_max, bins)
        ale_vals = np.zeros(bins)
        for i, grid_val in enumerate(grid_vals):
            synthetic_data = single_obs.to_frame().T.copy()
            synthetic_data[feature] = grid_val
            pred = self._predict(synthetic_data)
            ale_vals[i] = pred[0]
        ale_vals = ale_vals - np.mean(ale_vals)
        return {"grid_values": grid_vals, "ale": ale_vals}

    def _compute_lime(self, num_instances=10, num_samples=1000, alpha=0.001):
        """Compute LIME explanations averaged over multiple instances - with fixed seed."""
        # Set random seed for reproducibility
        np.random.seed(42)
        
        if self.obs_index is not None:
            # Single observation mode - use the observation index as seed
            scaler = StandardScaler()
            scaler.fit(self.data[self.features])
            X_scaled = scaler.transform(self.X[self.features])
            X_scaled_df = pd.DataFrame(X_scaled, columns=self.features)
            instance_indices = [0]
        else:
            # Full dataset mode - use fixed seed
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(self.X[self.features])
            X_scaled_df = pd.DataFrame(X_scaled, columns=self.features)
            instance_indices = np.random.choice(len(self.X), min(num_instances, len(self.X)), replace=False)

        stds = np.std(scaler.transform(self.data[self.features]), axis=0)
        stds = np.where(stds == 0, 1e-6, stds)
        coefs_list = []

        for instance_idx in instance_indices:
            instance = X_scaled_df.iloc[instance_idx][self.features].values
            X_perturbed = np.tile(instance, (num_samples, 1))

            for i in range(num_samples):
                noise = np.random.normal(0, stds, len(self.features))
                X_perturbed[i] += noise

            X_perturbed = np.nan_to_num(X_perturbed, nan=0.0, posinf=0.0, neginf=0.0)
            X_perturbed = np.clip(X_perturbed, -10, 10)

            X_perturbed_df = pd.DataFrame(X_perturbed, columns=self.features)
            X_perturbed_df = X_perturbed_df.fillna(0)

            # Convert back to original scale for predictions
            try:
                X_perturbed_orig = scaler.inverse_transform(X_perturbed)
            except ValueError:
                X_perturbed_orig = X_perturbed

            X_perturbed_orig_df = pd.DataFrame(X_perturbed_orig, columns=self.features)
            X_perturbed_orig_df = X_perturbed_orig_df.fillna(0)

            # Predict safely
            try:
                preds = self._predict(X_perturbed_orig_df)
            except Exception:
                preds = self._predict(X_perturbed_orig_df.fillna(0))

            denom = 2 * (np.mean(stds) ** 2)
            if np.isnan(denom) or denom == 0:
                denom = 1e-6

            weights = np.exp(-np.sum((X_perturbed - instance) ** 2, axis=1) / denom)
            weights = np.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0)

            # Local linear fit (LASSO)
            lasso = Lasso(alpha=alpha, random_state=42)  # Fixed random state
            try:
                lasso.fit(X_perturbed, preds, sample_weight=weights)
                coefs_list.append(lasso.coef_)
            except Exception:
                coefs_list.append(np.zeros(len(self.features)))

        return np.mean(coefs_list, axis=0) if coefs_list else np.zeros(len(self.features))
    
    def _get_permutation_effect(self, obs_data, feature):
        """Compute local permutation effect for an individual observation."""
        obs_data = obs_data.copy()
        baseline_pred = float(self._predict(obs_data[self.features])[0])

        # Replace the feature with a random value drawn from the full-data distribution
        X_temp = obs_data[self.features].copy()
        X_temp[feature] = np.random.permutation(self.X_full[feature].values)[:1][0]

        perm_pred = float(self._predict(X_temp)[0])
        local_effect = baseline_pred - perm_pred
        return float(local_effect)

    # ==========================================================
    # INDIVIDUAL OBSERVATION ANALYSIS - SAME STRUCTURE AS FULL DATA
    # ==========================================================

    def _analyze_individual_observations(self):
        """Fixed: Properly computes local effects for each observation and method"""
        if self.obs_index is None:
            return None
            
        individual_results = []
        obs_data = self.X.copy()
        actual_prediction = float(self._predict(obs_data)[0])
        
        for feature in self.features:
            # COMPUTE LOCAL EFFECTS BASED ON METHOD - DON'T FALL BACK TO GLOBAL VALUES
            if self.method == "shap":
                effect = self._get_shap_effect(obs_data, feature)
            elif self.method == "pdp":
                effect = self._get_pdp_effect(obs_data, feature)
            elif self.method == "ale":
                effect = self._get_ale_effect(obs_data, feature)
            elif self.method == "lime":
                effect = self._get_lime_effect(obs_data, feature)
            elif self.method == "permutation":
                effect = self._get_permutation_effect(obs_data, feature)
            elif self.method in ["ice", "cice", "dice"]:
                # Use ICE-based effect for individual observation
                if self.method == "cice":
                    ice_result = self._compute_ice_single_observation(feature, centered=True)
                elif self.method == "dice":
                    ice_result = self._compute_ice_derivative_single(feature)
                else:
                    ice_result = self._compute_ice_single_observation(feature, centered=False)
                
                if ice_result is not None:
                    effect = ice_result["slope"]
                else:
                    effect = self._compute_local_slope(feature, obs_data)
            elif self.method == "coeff":
                # For coefficients, use global value (same for all observations)
                if hasattr(self.original_model, "coef_"):
                    feature_idx = self.features.index(feature)
                    effect = float(np.ravel(self.original_model.coef_)[feature_idx])
                else:
                    effect = 0.0
            elif self.method == "correlation":
                # For correlation, compute local correlation
                try:
                    X_corr = self.X_full
                    preds_corr = self._predict(X_corr)
                    corr = np.corrcoef(X_corr[feature], preds_corr)[0, 1]
                    effect = corr if not np.isnan(corr) else 0.0
                except:
                    effect = 0.0
            else:
                effect = 0.0
            
            sign = self._sign_label(effect)
            aligned = sign == self.expected_sign
            status = "ALIGNED" if aligned else "MISALIGNED"
            
            individual_results.append({
                "Observation_Index": self.obs_index,
                "Feature": feature,
                "Feature_Value": float(self.X.iloc[0][feature]),
                "Prediction": actual_prediction,
                "Effect": effect,
                "Sign": sign,
                "Expected_Sign": self.expected_sign,
                "Aligned": aligned,
                "Status": status
            })
        
        self._individual_results = pd.DataFrame(individual_results)
        return self._individual_results

    def _compute_local_slope(self, feature, obs_data):
        """Compute local slope using small perturbations around observation"""
        try:
            original_value = float(obs_data[feature].iloc[0])
            feature_std = float(self.X_full[feature].std())
            
            # Create small perturbations
            perturbations = [original_value - 0.1 * feature_std, original_value + 0.1 * feature_std]
            predictions = []
            
            for perturb_val in perturbations:
                temp_data = obs_data.copy()
                temp_data[feature] = perturb_val
                pred = float(self._predict(temp_data)[0])
                predictions.append(pred)
            
            # Compute slope
            if len(predictions) == 2:
                slope = (predictions[1] - predictions[0]) / (perturbations[1] - perturbations[0])
                return slope
            else:
                return 0.0
                
        except:
            return 0.0

    def _get_shap_effect(self, obs_data, feature):
        """Get SHAP effect for individual observation."""
        X_bg = self.X_full
        X_eval = obs_data[self.features]

        def raw_predict(X):
            # accept DataFrame or ndarray
            if isinstance(X, pd.DataFrame):
                arr = X.values
            else:
                arr = X
            if hasattr(self.original_model, "predict_proba"):
                preds = self.original_model.predict_proba(arr)
                if preds.ndim == 2 and preds.shape[1] >= 2:
                    return preds[:, 1]
                return preds.ravel()
            return np.array(self.original_model.predict(arr)).ravel()

        # Use function explainer to ensure consistency with custom predict
        explainer = shap.Explainer(raw_predict, X_bg)
        shap_values = explainer(X_eval)
        feature_idx = self.features.index(feature)
        # shap_values.values shape: (1, n_features)
        if hasattr(shap_values, "values"):
            return float(shap_values.values[0][feature_idx])
        else:
            return float(np.array(shap_values)[0][feature_idx])

    def _get_pdp_effect(self, obs_data, feature):
        """Get PDP-based effect for individual observation, consistent with full PDP."""
        estimator = self.original_model if self.original_model is not None else self.model

        try:
            # Use custom PDP first for robustness
            pd_result = self._custom_partial_dependence(estimator, self.X_full, feature, grid_resolution=50, predict_fn=self._predict)
            grid_vals = pd_result["grid_values"]
            pdp_vals = pd_result["average"]

            # Fallback to sklearn PDP if custom fails
            if len(grid_vals) <= 1 or np.allclose(pdp_vals, 0):
                pd_result = partial_dependence(
                    estimator, self.X_full, [feature], kind="average", grid_resolution=50
                )
                if "values" in pd_result:
                    grid_vals = pd_result["values"][0]
                    pdp_vals = pd_result["average"][0]
                else:
                    grid_vals = pd_result["grid_values"]
                    pdp_vals = pd_result["average"]
        except Exception:
            # final fallback: compute manually
            feature_min, feature_max = self.X_full[feature].min(), self.X_full[feature].max()
            grid_vals = np.linspace(feature_min, feature_max, 50)
            pdp_vals = []
            for v in grid_vals:
                X_temp = self.X_full.copy()
                X_temp[feature] = v
                pdp_vals.append(np.mean(self._predict(X_temp)))
            pdp_vals = np.array(pdp_vals)

        # --- local slope (effect around obs value) ---
        feature_value = obs_data[feature].iloc[0]
        closest_idx = int(np.argmin(np.abs(grid_vals - feature_value)))

        # use 2-4 point window for local slope
        window_size = min(3, len(grid_vals) - 1)
        start_idx = max(0, closest_idx - window_size)
        end_idx = min(len(grid_vals), closest_idx + window_size + 1)

        local_grid = grid_vals[start_idx:end_idx]
        local_pdp = pdp_vals[start_idx:end_idx]

        if len(local_grid) >= 2:
            slope = float(np.polyfit(local_grid, local_pdp, 1)[0])
        else:
            slope = 0.0

        return slope

    def _get_ale_effect(self, obs_data, feature):
        """Get ALE-based effect for individual observation using local slope on ALE grid."""
        ale_result = self._compute_ale_single(feature, bins=50)
        grid_vals = np.array(ale_result["grid_values"])
        ale_vals = np.array(ale_result["ale"])

        feature_value = obs_data[feature].iloc[0]
        closest_idx = int(np.argmin(np.abs(grid_vals - feature_value)))

        window_size = min(2, len(grid_vals) - 1)
        start_idx = max(0, closest_idx - window_size)
        end_idx = min(len(grid_vals), closest_idx + window_size + 1)

        local_grid = grid_vals[start_idx:end_idx]
        local_ale = ale_vals[start_idx:end_idx]

        if len(local_grid) >= 2:
            slope = np.polyfit(local_grid, local_ale, 1)[0]
            return float(slope)
        return 0.0

    def _get_lime_effect(self, obs_data, feature):
        """Get LIME effect for individual observation with deterministic results."""
        # Set random seed based on observation index for reproducibility
        if self.obs_index is not None:
            random_seed = self.obs_index
        else:
            random_seed = 42
        
        # Use a simplified LIME computation for single observation
        np.random.seed(random_seed)
        
        feature_idx = self.features.index(feature)
        
        # For single observation, compute LIME locally
        scaler = StandardScaler()
        scaler.fit(self.data[self.features])
        
        # Get the current observation
        instance = scaler.transform(obs_data[self.features])[0]
        
        # Generate perturbations around this observation
        num_samples = 500  # Reduced for speed but consistent
        X_perturbed = np.tile(instance, (num_samples, 1))
        
        stds = np.std(scaler.transform(self.data[self.features]), axis=0)
        stds = np.where(stds == 0, 1e-6, stds)
        
        for i in range(num_samples):
            noise = np.random.normal(0, stds, len(self.features))
            X_perturbed[i] += noise
        
        X_perturbed = np.nan_to_num(X_perturbed, nan=0.0, posinf=0.0, neginf=0.0)
        X_perturbed = np.clip(X_perturbed, -10, 10)
        
        # Convert back to original scale for predictions
        try:
            X_perturbed_orig = scaler.inverse_transform(X_perturbed)
        except ValueError:
            X_perturbed_orig = X_perturbed
        
        X_perturbed_orig_df = pd.DataFrame(X_perturbed_orig, columns=self.features)
        X_perturbed_orig_df = X_perturbed_orig_df.fillna(0)
        
        # Predict
        try:
            preds = self._predict(X_perturbed_orig_df)
        except Exception:
            preds = self._predict(X_perturbed_orig_df.fillna(0))
        
        # Compute weights (closer to original instance = higher weight)
        denom = 2 * (np.mean(stds) ** 2)
        if np.isnan(denom) or denom == 0:
            denom = 1e-6
        
        weights = np.exp(-np.sum((X_perturbed - instance) ** 2, axis=1) / denom)
        weights = np.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Local linear fit (LASSO with fixed alpha)
        alpha = 0.001
        lasso = Lasso(alpha=alpha, random_state=random_seed)
        
        try:
            lasso.fit(X_perturbed, preds, sample_weight=weights)
            coef = lasso.coef_[feature_idx] if feature_idx < len(lasso.coef_) else 0.0
        except Exception:
            coef = 0.0
        
        return float(coef)

    # ==========================================================
    # INDIVIDUAL OBSERVATION ANALYSIS - SAME STRUCTURE AS FULL DATA
    # ==========================================================

    class IndividualAnalysis:
        def __init__(self, parent):
            self.parent = parent

        @property
        def table(self):
            """Get individual analysis results in clean matrix format"""
            if self.parent._individual_results is None:
                self.parent._analyze_individual_observations()
            if self.parent._individual_results is None:
                return "No individual analysis available. Use obs_index parameter."
            
            df = self.parent._individual_results.copy()
            
            # Create clean Modeva-style output
            result_data = []
            for _, row in df.iterrows():
                result_data.append({
                    'Feature': row['Feature'],
                    'Value': f"{row['Effect']:.6f}",
                    'Sign': row['Sign'],
                    'Alignment': 'Aligned' if row['Aligned'] else 'Misaligned'
                })
            
            result_df = pd.DataFrame(result_data)
            
            # Sort by absolute value for better visualization
            result_df = result_df.reindex(
                df['Effect'].abs().sort_values(ascending=False).index
            )
            result_df = result_df.reset_index(drop=True)
            
            return result_df

        @property
        def summary_table(self):
            """Get clean summary table for individual observation"""
            if self.parent._individual_results is None:
                self.parent._analyze_individual_observations()

            if self.parent._individual_results is None:
                return "No individual analysis available. Use obs_index parameter."

            aligned_count = len(self.parent._individual_results[self.parent._individual_results["Aligned"] == True])
            total_count = len(self.parent._individual_results)

            overall_alignment = "ALIGNED" if aligned_count > total_count / 2 else "MISALIGNED"

            summary_df = pd.DataFrame([{
                "Observation_Index": self.parent.obs_index,
                "Prediction_Value": self.parent._individual_results["Prediction"].iloc[0],
                "Total_Features": total_count,
                "Aligned_Features": aligned_count,
                "Misaligned_Features": total_count - aligned_count,
                "Alignment_Rate": f"{aligned_count / total_count:.1%}",
                "Aggregated_Result": overall_alignment
            }])

            return summary_df

        def plot(self):
            """Generate plot for individual observation"""
            if self.parent._individual_results is None:
                self.parent._analyze_individual_observations()
            
            if self.parent._individual_results is None:
                print("No individual analysis available. Use obs_index parameter.")
                return

            # Use the parent's plot method which handles individual observations correctly
            self.parent.plot()

    @property
    def individual_analysis(self):
        """Access individual analysis with same structure as full data"""
        return self.IndividualAnalysis(self)

    class MultiObservationAlignment:
        def __init__(self, parent):
            self.parent = parent

        def _get_alignment_data(self, range_input):
            """Helper method to get alignment data for the range - same logic as plot_observation_alignment_summary"""
            if not hasattr(range_input, "__iter__"):
                range_input = [range_input]

            # Collect data using the same logic as plot_observation_alignment_summary
            rows = []
            for idx in range_input:
                # Create temporary detector for this observation
                temp = ConceptualMisalignmentDetector(
                    data=self.parent.data,
                    features=self.parent.features,
                    target_var=self.parent.target_var,
                    model=self.parent.original_model,
                    method=self.parent.method,
                    expected_sign=self.parent.expected_sign,
                    obs_index=idx,
                )
                
                # Compute individual analysis to get local effects
                temp._compute_results_only()
                individual_results = temp._analyze_individual_observations()
                
                if individual_results is None or len(individual_results) == 0:
                    continue

                # Use the individual analysis results which have correct local effects
                for _, r in individual_results.iterrows():
                    # Get the effect value from individual analysis (already computed locally)
                    effect = r['Effect']
                    aligned = r['Aligned']
                    sign = r['Sign']
                    
                    rows.append({
                        "Observation": f"Obs {idx}",
                        "Observation_Index": idx,
                        "Feature": r['Feature'],
                        "Aligned": bool(aligned),
                        "Magnitude": round(abs(effect), 3),
                        "Sign": sign,
                        "Effect": effect,
                        "Feature_Value": r.get('Feature_Value', 0),
                        "Prediction": r.get('Prediction', 0)
                    })

            return pd.DataFrame(rows) if rows else pd.DataFrame()

        def table(self, range_input):
            """Get alignment results in clean table format only"""
            df_all = self._get_alignment_data(range_input)
            
            if df_all.empty:
                return pd.DataFrame({"Message": ["No alignment data available for selected observations."]})
            
            # Create clean table format
            result_data = []
            for _, row in df_all.iterrows():
                result_data.append({
                    'Observation': row['Observation'],
                    'Feature': row['Feature'],
                    'Effect': f"{row['Effect']:.6f}",
                    'Sign': row['Sign'],
                    'Alignment': 'Aligned' if row['Aligned'] else 'Misaligned',
                    'Magnitude': f"{row['Magnitude']:.3f}"
                })
            
            result_df = pd.DataFrame(result_data)
            
            # Sort by observation and magnitude for better visualization
            result_df['abs_effect'] = result_df['Effect'].astype(float).abs()
            result_df = result_df.sort_values(['Observation', 'abs_effect'], ascending=[True, False])
            result_df = result_df.drop('abs_effect', axis=1)
            result_df = result_df.reset_index(drop=True)
            
            return result_df

        def summary_table(self, range_input):
            """Get summary table only"""
            df_all = self._get_alignment_data(range_input)
            
            if df_all.empty:
                return pd.DataFrame({"Message": ["No alignment data available for selected observations."]})
            
            obs_unique = df_all['Observation'].unique()
            summary_data = []
            
            for obs in obs_unique:
                sub = df_all[df_all["Observation"] == obs]
                aligned_count = len(sub[sub["Aligned"] == True])
                total_count = len(sub)
                
                overall_alignment = "ALIGNED" if aligned_count > total_count / 2 else "MISALIGNED"
                obs_index = sub['Observation_Index'].iloc[0] if 'Observation_Index' in sub.columns else int(obs.split()[-1])
                
                summary_data.append({
                    "Observation": obs,
                    "Observation_Index": obs_index,
                    "Prediction_Value": sub["Prediction"].iloc[0] if "Prediction" in sub.columns else 0,
                    "Total_Features": total_count,
                    "Aligned_Features": aligned_count,
                    "Misaligned_Features": total_count - aligned_count,
                    "Alignment_Rate": f"{aligned_count / total_count:.1%}",
                    "Aggregated_Result": overall_alignment
                })
            
            summary_df = pd.DataFrame(summary_data)
            return summary_df
        
        @staticmethod
        def eda_style():
            return dict(
                paper_bgcolor="white",
                plot_bgcolor="white",
                margin=dict(l=60, r=40, t=60, b=60),
                font=dict(family="Arial, sans-serif", size=12, color="black"),
                xaxis=dict(
                    showgrid=True,
                    gridcolor="lightgray",
                    zeroline=False,
                    showline=True,
                    linecolor="gray",
                    mirror=True
                ),
                yaxis=dict(
                    showgrid=True,
                    gridcolor="lightgray",
                    zeroline=False,
                    showline=True,
                    linecolor="gray",
                    mirror=True
                ),
                legend=dict(
                    bgcolor="rgba(255,255,255,0.8)",
                    bordercolor="gray",
                    borderwidth=1
                ),
                shapes=[]
            )

        def plot(self, range_input):
            """Generate plot only - same logic as plot_observation_alignment_summary"""
            import plotly.graph_objects as go
            
            df_all = self._get_alignment_data(range_input)
            
            if df_all.empty:
                print("No alignment data available for selected observations.")
                return

            features = [f for f in self.parent.features if f in df_all["Feature"].values]
            if not features:
                features = list(df_all["Feature"].unique())

            obs_unique = list(dict.fromkeys(df_all["Observation"].tolist()))

            # Prepare positive (aligned) and negative (misaligned) matrices
            pos_vals = {feat: [] for feat in features}
            neg_vals = {feat: [] for feat in features}
            effect_vals = {feat: [] for feat in features}

            for obs in obs_unique:
                sub = df_all[df_all["Observation"] == obs].set_index("Feature")
                for feat in features:
                    if feat in sub.index:
                        mag = float(sub.loc[feat, "Magnitude"])
                        effect = float(sub.loc[feat, "Effect"])
                        aligned = bool(sub.loc[feat, "Aligned"])
                        if aligned:
                            pos_vals[feat].append(mag)
                            neg_vals[feat].append(0.0)
                            effect_vals[feat].append(effect)
                        else:
                            pos_vals[feat].append(0.0)
                            neg_vals[feat].append(-mag)
                            effect_vals[feat].append(effect)
                    else:
                        pos_vals[feat].append(0.0)
                        neg_vals[feat].append(0.0)
                        effect_vals[feat].append(0.0)

            # Build figure
            fig = go.Figure()

            # Misaligned (red, left)
            for feat in features:
                x = neg_vals[feat]
                effects = effect_vals[feat]
                if all(v == 0 for v in x):
                    continue
                
                hover_texts = []
                for i, val in enumerate(x):
                    if val != 0:
                        hover_texts.append(
                            f"Feature: {feat}<br>Obs: {obs_unique[i]}<br>"
                            f"Misaligned<br>Effect: {effects[i]:.3f}<br>|effect|: {abs(val):.3f}"
                        )
                    else:
                        hover_texts.append("")
                
                fig.add_trace(go.Bar(
                    x=x,
                    y=obs_unique,
                    orientation='h',
                    marker=dict(color='red', line=dict(color='white', width=1)),
                    hovertemplate="%{customdata}<extra></extra>",
                    customdata=hover_texts,
                    showlegend=False,
                    name=f"{feat} (Misaligned)"
                ))

            # Aligned (green, right)
            for feat in features:
                x = pos_vals[feat]
                effects = effect_vals[feat]
                if all(v == 0 for v in x):
                    continue
                
                hover_texts = []
                for i, val in enumerate(x):
                    if val != 0:
                        hover_texts.append(
                            f"Feature: {feat}<br>Obs: {obs_unique[i]}<br>"
                            f"Aligned<br>Effect: {effects[i]:.3f}<br>|effect|: {val:.3f}"
                        )
                    else:
                        hover_texts.append("")
                
                fig.add_trace(go.Bar(
                    x=x,
                    y=obs_unique,
                    orientation='h',
                    marker=dict(color='green', line=dict(color='white', width=1)),
                    hovertemplate="%{customdata}<extra></extra>",
                    customdata=hover_texts,
                    showlegend=False,
                    name=f"{feat} (Aligned)"
                ))

            # Layout
            fig.update_layout(
                barmode='relative',
                bargap=0.05,
                title=(
                    f"Feature Alignment per Observation ({obs_unique[0]} … {obs_unique[-1]})"
                    if len(obs_unique) > 0 else "Feature Alignment"
                ),
                xaxis_title="Signed effect (left = misaligned, right = aligned)",
                yaxis=dict(title="Observation", autorange="reversed"),
                template="plotly_white",
                height=max(400, 45 * len(obs_unique)),
                margin=dict(l=140, r=80, t=80, b=60)
            )

            # Center line
            fig.add_vline(x=0, line=dict(color="black", dash="dash"))
            fig.update_layout(**self.eda_style())
            fig.show()

    # Add this property to the ConceptualMisalignmentDetector class
    @property
    def multi_observation_alignment(self):
        """Access multi-observation alignment functionality"""
        return self.MultiObservationAlignment(self)

    # ==========================================================
    # SUMMARY TABLE METHOD
    # ==========================================================

    # ==========================================================
    # INDIVIDUAL ANALYSIS RANGE - NEW FUNCTIONALITY
    # ==========================================================

    class IndividualAnalysisRange:
        def __init__(self, parent):
            self.parent = parent
            self._range_results = {}

        def _parse_range_input(self, range_input):
            """Parse various range input formats into a list of indices"""
            if range_input is None:
                return []
            
            if isinstance(range_input, int):
                return [range_input]
            
            if isinstance(range_input, slice):
                start = range_input.start if range_input.start is not None else 0
                stop = range_input.stop if range_input.stop is not None else len(self.parent.data)
                step = range_input.step if range_input.step is not None else 1
                return list(range(start, stop, step))
            
            if isinstance(range_input, range):
                return list(range_input)
            
            if isinstance(range_input, (list, tuple)):
                return list(range_input)
            
            return []

        def _get_individual_analysis_for_observation(self, obs_index):
            """Get individual analysis for a specific observation"""
            # Create temporary detector for this observation
            temp_detector = ConceptualMisalignmentDetector(
                data=self.parent.data,
                features=self.parent.features,
                target_var=self.parent.target_var,
                model=self.parent.original_model,
                expected_sign=self.parent.expected_sign,
                method=self.parent.method,
                obs_index=obs_index
            )
            
            # Compute results
            temp_detector._compute_results_only()
            temp_detector._analyze_individual_observations()
            
            return temp_detector

        def table(self, range_input):
            """Get individual analysis results for a range of observations in clean matrix format"""
            obs_indices = self._parse_range_input(range_input)
            
            if not obs_indices:
                return pd.DataFrame()
            
            all_results = []
            
            for obs_index in obs_indices:
                temp_detector = self._get_individual_analysis_for_observation(obs_index)
                
                if temp_detector._individual_results is not None:
                    for _, row in temp_detector._individual_results.iterrows():
                        all_results.append({
                            'Observation': f"obs {obs_index}",
                            'Feature': row['Feature'],
                            'Value': f"{row['Effect']:.6f}",
                            'Sign': row['Sign'],
                            'Alignment': 'Aligned' if row['Aligned'] else 'Misaligned'
                        })
            
            result_df = pd.DataFrame(all_results)
            
            if not result_df.empty:
                # Sort by observation and absolute value for better visualization
                result_df['abs_value'] = result_df['Value'].astype(float).abs()
                result_df = result_df.sort_values(['Observation', 'abs_value'], ascending=[True, False])
                result_df = result_df.drop('abs_value', axis=1)
                result_df = result_df.reset_index(drop=True)
            
            return result_df

        def summary_table(self, range_input):
            """Get clean summary table for a range of observations"""
            obs_indices = self._parse_range_input(range_input)
            
            if not obs_indices:
                return pd.DataFrame()
            
            summary_data = []
            
            for obs_index in obs_indices:
                temp_detector = self._get_individual_analysis_for_observation(obs_index)
                
                if temp_detector._individual_results is not None:
                    aligned_count = len(temp_detector._individual_results[temp_detector._individual_results["Aligned"] == True])
                    total_count = len(temp_detector._individual_results)
                    
                    overall_alignment = "ALIGNED" if aligned_count > total_count / 2 else "MISALIGNED"
                    
                    summary_data.append({
                        "Observation_Index": obs_index,
                        "Prediction_Value": temp_detector._individual_results["Prediction"].iloc[0],
                        "Total_Features": total_count,
                        "Aligned_Features": aligned_count,
                        "Misaligned_Features": total_count - aligned_count,
                        "Alignment_Rate": f"{aligned_count / total_count:.1%}",
                        "Aggregated_Result": overall_alignment
                    })
            
            return pd.DataFrame(summary_data)

        def plot(self, range_input):
            """Generate plots for a range of observations"""
            obs_indices = self._parse_range_input(range_input)
            
            if not obs_indices:
                print("No valid observations provided.")
                return
            
            for obs_index in obs_indices:
                print(f"\n=== Plotting Observation {obs_index} ===")
                temp_detector = self._get_individual_analysis_for_observation(obs_index)
                temp_detector.plot()

        def get_individual_analysis(self, obs_index):
            """Get individual analysis object for a specific observation"""
            temp_detector = self._get_individual_analysis_for_observation(obs_index)
            return temp_detector.individual_analysis

        def display_report(self, range_input):
            """Display comprehensive report for a range of observations"""
            obs_indices = self._parse_range_input(range_input)
            
            if not obs_indices:
                return "No valid observations provided."
            
            report_lines = []
            report_lines.append("COMPREHENSIVE INDIVIDUAL ANALYSIS RANGE REPORT")
            report_lines.append("=" * 100)
            report_lines.append(f"Total Observations Analyzed: {len(obs_indices)}")
            report_lines.append(f"Method: {self.parent.method.upper()} | Expected Sign: {self.parent.expected_sign}")
            report_lines.append("")
            
            # Get summary data
            summary_df = self.summary_table(range_input)
            
            if summary_df.empty:
                return "No analysis data available for the specified range."
            
            # Overall statistics
            total_obs = len(summary_df)
            aligned_obs = len(summary_df[summary_df["Aggregated_Result"] == "ALIGNED"])
            misaligned_obs = total_obs - aligned_obs
            
            report_lines.append("OVERALL SUMMARY:")
            report_lines.append("=" * 60)
            report_lines.append(f"Total Observations: {total_obs}")
            report_lines.append(f"Aligned Observations: {aligned_obs} ({aligned_obs/total_obs:.1%})")
            report_lines.append(f"Misaligned Observations: {misaligned_obs} ({misaligned_obs/total_obs:.1%})")
            report_lines.append("")
            
            # Detailed analysis for each observation
            report_lines.append("DETAILED OBSERVATION ANALYSIS:")
            report_lines.append("=" * 100)
            
            for obs_index in obs_indices:
                temp_detector = self._get_individual_analysis_for_observation(obs_index)
                
                if temp_detector._individual_results is None:
                    continue
                
                obs_summary = summary_df[summary_df["Observation_Index"] == obs_index]
                
                if not obs_summary.empty:
                    report_lines.append(f"{'obs':<10} {'Feature':<15} {'Value':>10} {'Sign':>10} {'Status':>12}")
                    report_lines.append("-" * 80)
                    
                    for _, row in temp_detector._individual_results.iterrows():
                        status = "ALIGNED" if row['Aligned'] else "MISALIGNED"
                        report_lines.append(
                            f"{f'obs {obs_index}':<10} {row['Feature']:<15} {row['Effect']:>10.4f} {row['Sign']:>10} {status:>12}"
                        )
                    
                    report_lines.append("-" * 80)
                    report_lines.append(
                        f"SUMMARY for obs {obs_index}: Aligned {obs_summary['Aligned_Features'].iloc[0]}/{obs_summary['Total_Features'].iloc[0]} | Result: {obs_summary['Aggregated_Result'].iloc[0]}"
                    )
                    report_lines.append("")
            
            # Final conclusion
            if aligned_obs > misaligned_obs:
                report_lines.append("OVERALL: MAJORITY OF OBSERVATIONS ARE ALIGNED")
            else:
                report_lines.append("OVERALL: MAJORITY OF OBSERVATIONS ARE MISALIGNED")
            
            return "\n".join(report_lines)
        
    # Add the individual_analysis_range property to the main class
    @property
    def individual_analysis_range(self):
        """Access individual analysis range functionality"""
        return self.IndividualAnalysisRange(self)

    # Add this property to the ConceptualMisalignmentDetector class
    # Place this right after the individual_analysis property in your existing code



    def summary_table(self):
        """
        Returns a clean, minimal, beautiful alignment results table.
        Only shows: Feature, Value, Sign, Status
        No extra text, no lines, no method guide — perfect for reports/dashboards.
        """
        if self._results is None:
            self._compute_results_only()

        # Find the numeric value column dynamically
        val_col = None
        possible_cols = ["Value", "Coefficient", "Mean_SHAP", "Slope", "Correlation", 
                        "Permutation_Importance", "LIME_Coefficient", "Effect", "ICE_Slope"]
        for col in possible_cols:
            if col in self._results.columns:
                val_col = col
                break
        if val_col is None:
            numeric_cols = self._results.select_dtypes(include="number").columns
            val_col = numeric_cols[0] if len(numeric_cols) > 0 else "Value"

        # Build clean result table
        result_df = self._results[["Feature", val_col, "Sign", "Aligned"]].copy()
        result_df = result_df.rename(columns={val_col: "Value", "Aligned": "Status"})
        result_df["Status"] = result_df["Status"].map({True: "ALIGNED", False: "MISALIGNED"})
        result_df["Value"] = result_df["Value"].round(4)
        result_df = result_df.sort_values("Value", key=abs, ascending=False)  # Optional: sort by impact

        # Reset index for clean look
        result_df = result_df.reset_index(drop=True)

        return result_df

    # ==========================================================
    # LEGACY METHODS FOR BACKWARD COMPATIBILITY
    # ==========================================================

    def _run(self):
        """Legacy method - computes results and plots together"""
        self._compute_results_only()
        self._run_plot_only()

    def __call__(self):
        """Legacy call - returns table only"""
        return self.table

