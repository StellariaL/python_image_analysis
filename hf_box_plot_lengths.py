import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

filename="D:\\Ruoheng_Li\\20261119-remove_endoderm\\1119-rm_patch-nc_length.csv"

df=pd.read_csv(filename)


# Set the visual style
sns.set_theme(style='white',font_scale=1.5) # default font scale is 1

# Create boxplot
plt.figure(figsize=(6, 4))
ax = sns.boxplot(x='time', y='nc_length', data=df,
                order=['0h', '2h'],
                 linewidth=1.5,
                 boxprops=dict(facecolor='white', edgecolor='black'),
                 whiskerprops=dict(color='black'),
                 capprops=dict(color='black'),
                 medianprops=dict(color='black'),
                 flierprops=dict(markerfacecolor='black', markeredgecolor='black'),
                 width=0.4)

# plot individual data points
sns.stripplot(x='time', y='nc_length', data=df, color='black', alpha=0.7, jitter=False)


# Improve layout
plt.ylim((0,2000))
plt.title('')
plt.tight_layout()
plt.show()
