'''
Figures for credit portfolio allocation analysis.
'''

# Import required libraries
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes


def plot_calibration(df_groups: pd.DataFrame, *, title: str) -> Axes:
    '''Plot observed delinquency against predicted risk by group.

    Args:
        df_groups: One row per group with predicted_pct and observed_pct
            on a 0–100 scale and the number of loans in loans.
        title: Title to display above the figure.

    Returns:
        Axes containing the calibration plot.
    '''
    upper_pct = df_groups[['predicted_pct', 'observed_pct']].max().max()
    axis_limit = max(0.1, upper_pct * 1.1)
    marker_sizes = df_groups['loans'].div(df_groups['loans'].max()).mul(120).clip(lower = 22)

    _, ax = plt.subplots(figsize = (6, 6), layout = 'constrained')

    # Equal scales make the diagonal a direct reference for calibration
    ax.plot([0, axis_limit], [0, axis_limit], linestyle = '--', color = 'orange', label = 'Predicted equals observed')
    ax.scatter(df_groups['predicted_pct'], df_groups['observed_pct'], s = marker_sizes, color = 'steelblue', alpha = 0.85, zorder = 3, clip_on = False, label = 'Validation groups')
    
    ax.set(title = title, xlabel = 'Mean predicted delinquency (%)', ylabel = 'Observed delinquency (%)', xlim = (0, axis_limit), ylim = (0, axis_limit), aspect = 'equal')
    ax.grid(alpha = 0.2)
    ax.legend(frameon = False, loc = 'upper left')

    return ax