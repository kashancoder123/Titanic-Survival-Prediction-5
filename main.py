import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Load Titanic dataset
titanic = sns.load_dataset('titanic')

# Group data: survival rate by age and class
survival_data = titanic.groupby(["age", "pclass"])["survived"].mean().reset_index()

# Create 3D plot
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')

# Plot points
ax.scatter(
    survival_data['age'],
    survival_data['pclass'],
    survival_data['survived'],
    c=survival_data['survived'],
    cmap='plasma',
    s=50
)
# Labels
ax.set_title("Titanic Survival Rate (3D)", fontsize=14)
ax.set_xlabel('Age')
ax.set_ylabel('Passenger Class')
ax.set_zlabel('Survival Rate')
plt.show()