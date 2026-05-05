#makes plot of how much data was recorded across time
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime
data_dir = Path("/Fridge/users/elena/Sentence_Decoding/data/Metzger2023Sentences/")

date_nums = {}

for mat_file in sorted(data_dir.rglob("*.mat")):
    date = mat_file.parent.name
    if date in date_nums:
        date_nums[date] += 1
    else: 
        date_nums[date] = 1




# Convert string keys to datetime objects
dates = [datetime.strptime(date, "%Y_%m_%d") for date in date_nums.keys()]
values = list(date_nums.values())

# Sort data by date (ensures correct plotting order)
dates, values = zip(*sorted(zip(dates, values)))

# Create the plot
fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(dates, values, width=1,color='red', edgecolor='black')  # Width controls bar thickness

# Format x-axis for better readability
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))  # Format dates
ax.xaxis.set_major_locator(mdates.DayLocator(interval=10))  # Tick every 10 days
plt.xticks(rotation=45)  # Rotate for clarity

# Labels and title
plt.xlabel("Date")
plt.ylabel("Recorded Blocks")
plt.title("Sentences Recorded Over Time")

plt.grid(axis='y', linestyle='--', alpha=0.7)  # Add horizontal grid for clarity
plt.tight_layout()  # Adjust layout to prevent overlap

# Show the plot
plt.savefig("/Fridge/users/elena/Sentence_Decoding/results/recorded_data.png",bbox_inches='tight')