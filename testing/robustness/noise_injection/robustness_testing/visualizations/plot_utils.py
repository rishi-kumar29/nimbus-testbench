import plotly.express as px
import plotly.io as pio
# def plot_impact(df, test_type=None, metric=None):
#     # fig = px.bar(
#     #     df,
#     #     x="Feature",
#     #     y="Difference",
#     #     color="Difference",
#     #     title=f"Robustness Impact - {test_type or 'All Tests'} | Metric: {metric or 'All'}",
#     #     color_continuous_scale="RdBu",
#     #     range_color=[df["Difference"].min(), df["Difference"].max()]
#     # )
#     # fig.update_layout(coloraxis=dict(cmid=0))
#     # fig.update_layout(xaxis_title="Feature", yaxis_title="Performance Drop")
#     #fig.show()

#     fig = px.bar(
#         df,
#         x="Feature",
#         y="Difference",
#         color="Metric",
#         barmode="group",
#         title=f"Robustness Impact - {test_type or 'All Tests'} | Metric: {metric or 'All Metric'}"
#     )

#     fig.update_layout(
#         xaxis_title="Feature",
#         yaxis_title="Performance Drop"
#     )

#     pio.write_html(fig, "robustness_plot.html", auto_open=True)

import plotly.express as px
import plotly.io as pio

def plot_impact(df, test_type=None, metric=None):
    df_plot = df.copy()

    # 🔹 Optional filtering (works for single or multiple)
    if test_type is not None:
        df_plot = df_plot[df_plot["Test Type"] == test_type]

    if metric is not None:
        df_plot = df_plot[df_plot["Metric"] == metric]

    if df_plot.empty:
        print("No data available for the selected filters.")
        return

    # 🔹 Generate one plot per Test Type
    for tt in df_plot["Test Type"].unique():
        df_tt = df_plot[df_plot["Test Type"] == tt]

        fig = px.bar(
            df_tt,
            x="Feature",
            y="Difference",
            color="Metric",
            barmode="group",
            title=f"Robustness Impact – {tt}"
        )

        fig.update_layout(
            xaxis_title="Feature",
            yaxis_title="Performance Drop"
        )

        filename = f"robustness_{tt.replace(' ', '_')}.html"
        pio.write_html(fig, filename, auto_open=True)
        


