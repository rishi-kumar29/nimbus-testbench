import matplotlib.pyplot as plt
import pandas as pd
import matplotlib.ticker as ticker

def plot_stressed_el_over_time(results_df: pd.DataFrame, title: str = "Credit Stress Test Results"):
    if not isinstance(results_df, pd.DataFrame) or results_df.empty:
        print("Error: Invalid or empty data provided for plotting.")
        return

    plt.figure(figsize=(12, 7))
    
    plt.plot(results_df.index, results_df['Stressed_EL'], label='Stressed Expected Loss', 
             color='red', marker='o', linewidth=2)
    
    plt.plot(results_df.index, results_df['Baseline_EL'], label='Baseline Expected Loss', 
             color='blue', linestyle='--', linewidth=2)
    
    plt.title(title, fontsize=16, fontweight='bold')
    plt.xlabel("Date", fontsize=12)
    plt.ylabel("Expected Loss ($)", fontsize=12)
    plt.legend(fontsize=11)
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    
    ax = plt.gca()
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f'${x:,.0f}'))
    plt.tight_layout()
    
    print(f"Displaying plot: {title}")
    plt.show()