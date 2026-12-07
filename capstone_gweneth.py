# ISM2411 Capstone - IT Help Desk Tickets Analysis
# Author: Gweneth Digman
# Date: December 6th, 2026

# Business Questions:
# 1. Which ticket types are the most frequent and how long do they take to resolve?
# 2. What is the average resolution time on each day of the week and how does it vary?
# 3. Which support channel receives the most volume of tickets throughout the week?

# AI Disclosure: 
# Used AI to help with the Syntax structure and debugging, data cleaning and creating visualizations.

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs("charts", exist_ok=True)

# - 1. LOAD ------------------------------------------------------
DATA_FILE = "data/capstone_it_helpdesk.csv" # dataset file
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.columns.tolist())
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())

# -- 2. CLEAN ----------------------------------------------------
# Document every decision with a comment explaining WHY

# Standardize column names
df.columns = df.columns.str.lower().str.replace(" ", "_")
print(df.columns.tolist())

# Drop rows missing essential identifiers
# Reason: cannot attribute revenue without an order date
df = df.dropna(subset=["opened_date"])
print(df.isnull().sum())

# Parse opened_date - coerce bad dates to NaT
df["opened_date"] = pd.to_datetime(df["opened_date"], format="mixed", errors="coerce")

# Remove invalid dates
# Reason: invalid dates cannot be used in weekday analysis
df = df.dropna(subset=["opened_date"])

print(df["opened_date"].isnull().sum())

# Clean billed amounts so they can be used in calculations
df["billed_amount"] = df["billed_amount"].str.replace("$", "", regex=False)
df["billed_amount"] = df["billed_amount"].str.replace(",", "", regex=False).astype(float)

print(df["billed_amount"].head())


# Keep negative billed amounts because billing does not affect ticket counts
print("Negative billed amounts:", (df["billed_amount"] < 0).sum())

# Remove impossible resolution times
# Reason: 9999 appears to be a placeholder and would distort the average
df = df[df["resolution_hours"] != 9999]

print(df["resolution_hours"].describe())


print("Missing satisfaction ratings:", df["satisfaction"].isnull().sum())

# Label missing channels as Unknown to preserve ticket records
df["channel"] = df["channel"].fillna("Unknown")

print(df["channel"].value_counts())


# Standardize category names to prevent inconsistent grouping
df["category"] = df["category"].str.strip().str.title()

# Correct misspellings to prevent duplicate categories
df["category"] = df["category"].replace(
    {"Netwrok": "Network", "Hard Ware": "Hardware"}
)

print(df["category"].value_counts())

# Remove duplicate rows to prevent counting tickets twice
print("Duplicate rows:", df.duplicated().sum())
df = df.drop_duplicates()

print("Clean shape:", df.shape)


# -- 3. Derived Columns -------------------------------------------------

# Extract the day of the week from the ticket opening date
df["day_of_week"] = df["opened_date"].dt.day_name()

print(df[["opened_date", "day_of_week"]].head())


# -- 4. Descriptive Summary
print("\nDescriptive stats (clean):")
print(df.describe())

print("\nTicket counts by category:")
print(df["category"].value_counts())


# -- 5. Business Question 1 -----------------------------------------------
# Which ticket types are the most frequent and how long do they take to resolve?
category_summary = df.groupby("category").agg(
    ticket_count=("ticket_id", "count"),
    avg_resolution_hours=("resolution_hours", "mean")
)

print(category_summary)

# Chart: Ticket counts by category
plt.figure(figsize=(10, 6))
plt.bar(category_summary.index, category_summary["ticket_count"], color="steelblue")

plt.title("Number of Tickets by Category")
plt.xlabel("Ticket Category")
plt.ylabel("Number of Tickets")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("charts/ticket_counts.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: Password Reset received the most tickets with 908,
# followed by Software with 865 tickets. Security received
# the fewest tickets with 330.

# Chart: Average resolution time by category
plt.figure(figsize=(10, 6))
plt.bar(category_summary.index, category_summary["avg_resolution_hours"], color="teal")

plt.title("Average Resolution Time by Category")
plt.xlabel("Ticket Category")
plt.ylabel("Average Resolution Time (Hours)")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("charts/category_resolution.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: Security tickets took the longest to resolve,
# averaging 29.19 hours, while Password Reset tickets had
# the shortest average resolution time of 0.93 hours.


# -- 6. Business Question 2 -----------------------------------------------
# What is the average resolution time on each day of the week and how does it vary?

weekday_resolution = df.groupby("day_of_week")["resolution_hours"].mean()

# Arrange days in chronological order
weekday_resolution = weekday_resolution.reindex(
    ["Monday", "Tuesday", "Wednesday", "Thursday",
     "Friday", "Saturday", "Sunday"]
)

print(weekday_resolution)

# Chart: Average resolution time by weekday
plt.figure(figsize=(10, 6))
plt.bar(weekday_resolution.index, weekday_resolution.values, color="steelblue")

plt.title("Average Resolution Time by Day of the Week")
plt.xlabel("Day of the Week")
plt.ylabel("Average Resolution Time (Hours)")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("charts/weekday_resolution.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: Tickets opened on weekends took significantly
# longer to resolve than those opened on weekdays. Sunday had
# the longest average resolution time of 22.90 hours,
# while Tuesday had the shortest at 8.06 hours.




# -- 7. Business Question 3 -----------------------------------------------
#  Which support channel receives the most volume of tickets throughout the week?
# [Analysis + chart]
channel_summary = df.groupby(["day_of_week", "channel"]).size().unstack(fill_value=0)

# Arrange days in chronological order
channel_summary = channel_summary.reindex(
    ["Monday", "Tuesday", "Wednesday", "Thursday",
     "Friday", "Saturday", "Sunday"]
)

print(channel_summary)

# Chart: Ticket volume by support channel and day
channel_summary.plot(kind="bar", figsize=(12, 6))

plt.title("Ticket Volume by Support Channel and Day")
plt.xlabel("Day of the Week")
plt.ylabel("Number of Tickets")
plt.legend(title="Support Channel")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("charts/channel_volume.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: Phone was the most frequently used support channel
# across every day of the week, reaching its highest volume
# on Mondays with 346 tickets. Ticket volume was noticeably
# lower across all support channels during the weekend.

# -- 8. Save Clean Data ---------------------------------------------------
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")