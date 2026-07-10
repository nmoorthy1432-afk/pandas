"""
Sales Data Analysis Mini-Project with Pandas
Demonstrates common data analysis workflows: loading, cleaning, exploring, and visualizing data.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# ============================================================================
# 1. CREATE SAMPLE DATA
# ============================================================================

def generate_sample_data():
    """Generate sample sales data for analysis."""
    np.random.seed(42)
    
    # Generate date range
    start_date = datetime(2023, 1, 1)
    dates = [start_date + timedelta(days=x) for x in range(365)]
    
    # Create sample data
    data = {
        'date': dates,
        'product': np.random.choice(['Laptop', 'Phone', 'Tablet', 'Monitor'], 365),
        'quantity': np.random.randint(1, 20, 365),
        'price': np.random.uniform(100, 2000, 365),
        'region': np.random.choice(['North', 'South', 'East', 'West'], 365),
        'salesperson': np.random.choice(['Alice', 'Bob', 'Charlie', 'Diana'], 365)
    }
    
    return pd.DataFrame(data)


# ============================================================================
# 2. DATA LOADING & EXPLORATION
# ============================================================================

def explore_data(df):
    """Display basic information about the dataset."""
    print("\n" + "="*70)
    print("DATA OVERVIEW")
    print("="*70)
    print(f"\nShape: {df.shape[0]} rows × {df.shape[1]} columns")
    print("\nFirst 5 rows:")
    print(df.head())
    print("\nData types:")
    print(df.dtypes)
    print("\nBasic statistics:")
    print(df.describe())
    print("\nMissing values:")
    print(df.isnull().sum())


# ============================================================================
# 3. DATA CLEANING & PREPARATION
# ============================================================================

def clean_data(df):
    """Clean and prepare data for analysis."""
    print("\n" + "="*70)
    print("DATA CLEANING")
    print("="*70)
    
    # Convert date to datetime
    df['date'] = pd.to_datetime(df['date'])
    
    # Calculate revenue
    df['revenue'] = df['quantity'] * df['price']
    
    # Extract useful date features
    df['year'] = df['date'].dt.year
    df['month'] = df['date'].dt.month
    df['day_of_week'] = df['date'].dt.day_name()
    df['week'] = df['date'].dt.isocalendar().week
    
    print("\nCleaned data shape:", df.shape)
    print("New columns created: revenue, year, month, day_of_week, week")
    
    return df


# ============================================================================
# 4. DATA ANALYSIS
# ============================================================================

def analyze_sales(df):
    """Perform key sales analysis."""
    print("\n" + "="*70)
    print("SALES ANALYSIS")
    print("="*70)
    
    # Total revenue
    total_revenue = df['revenue'].sum()
    print(f"\nTotal Revenue: ${total_revenue:,.2f}")
    
    # Revenue by product
    print("\n--- Revenue by Product ---")
    revenue_by_product = df.groupby('product')['revenue'].sum().sort_values(ascending=False)
    print(revenue_by_product)
    
    # Revenue by region
    print("\n--- Revenue by Region ---")
    revenue_by_region = df.groupby('region')['revenue'].sum().sort_values(ascending=False)
    print(revenue_by_region)
    
    # Sales by salesperson
    print("\n--- Total Sales by Salesperson ---")
    sales_by_person = df.groupby('salesperson').agg({
        'quantity': 'sum',
        'revenue': 'sum',
        'date': 'count'  # number of transactions
    }).rename(columns={'date': 'transactions'}).sort_values('revenue', ascending=False)
    print(sales_by_person)
    
    # Monthly revenue trend
    print("\n--- Monthly Revenue Trend ---")
    monthly_revenue = df.groupby(df['date'].dt.to_period('M'))['revenue'].sum()
    print(monthly_revenue)
    
    # Average transaction value
    print("\n--- Average Transaction Value ---")
    avg_transaction = df['revenue'].mean()
    print(f"${avg_transaction:,.2f}")
    
    # Best performing product-region combination
    print("\n--- Top Product-Region Combinations ---")
    top_combos = df.groupby(['product', 'region'])['revenue'].sum().sort_values(ascending=False).head(5)
    print(top_combos)


# ============================================================================
# 5. DATA FILTERING & COMPARISON
# ============================================================================

def filtered_analysis(df):
    """Perform filtered analysis."""
    print("\n" + "="*70)
    print("FILTERED ANALYSIS")
    print("="*70)
    
    # High-value transactions (top 10% by revenue)
    threshold = df['revenue'].quantile(0.9)
    high_value = df[df['revenue'] >= threshold]
    print(f"\nHigh-value transactions (top 10%, ≥${threshold:,.2f}):")
    print(f"Count: {len(high_value)}")
    print(f"Total: ${high_value['revenue'].sum():,.2f}")
    
    # Product performance in specific region
    print("\n--- Laptop Sales in North Region ---")
    laptops_north = df[(df['product'] == 'Laptop') & (df['region'] == 'North')]
    print(f"Transactions: {len(laptops_north)}")
    print(f"Revenue: ${laptops_north['revenue'].sum():,.2f}")
    print(f"Average price: ${laptops_north['price'].mean():,.2f}")
    
    # Day of week analysis
    print("\n--- Revenue by Day of Week ---")
    dow_analysis = df.groupby('day_of_week')['revenue'].agg(['sum', 'mean', 'count'])
    dow_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    dow_analysis = dow_analysis.reindex(dow_order)
    print(dow_analysis)


# ============================================================================
# 6. MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("\n🚀 PANDAS DATA ANALYSIS MINI-PROJECT")
    print("=" * 70)
    
    # Step 1: Generate sample data
    print("\n📊 Loading data...")
    df = generate_sample_data()
    
    # Step 2: Explore the data
    explore_data(df)
    
    # Step 3: Clean and prepare data
    df = clean_data(df)
    
    # Step 4: Perform analysis
    analyze_sales(df)
    
    # Step 5: Filtered analysis
    filtered_analysis(df)
    
    print("\n" + "="*70)
    print("✅ Analysis Complete!")
    print("="*70 + "\n")
