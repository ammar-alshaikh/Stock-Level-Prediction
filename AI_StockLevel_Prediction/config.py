"""
Configuration settings for the AI Stock Level Prediction System
"""
import os
from datetime import datetime

# Airtable Configuration
AIRTABLE_TOKEN = "patBeHZHR08r0EQpd.47e4247b469b0c2b3f4e1d51309dfaae2b345204c08b36459e0386278639a776"
AIRTABLE_BASE_ID = "appFwtmvhJXobyjWT"
CONSUMPTION_TABLE = "ConsumptionHistory"  # Update this to match your actual table name
STOCK_LEVEL_TABLE = "StockLevel"        # Update this to match your actual table name

# Forecasting Parameters
LEAD_TIME_DAYS = 30
SERVICE_LEVEL_Z_SCORE = 1.65  # 95% service level
MIN_DATA_DAYS = 30
TRAINING_MONTHS = 12
FALLBACK_ROLLING_DAYS = 90

# Prophet Configuration
PROPHET_CONFIG = {
    'daily_seasonality': False,
    'weekly_seasonality': True,
    'yearly_seasonality': True,
    'seasonality_mode': 'additive'
}

# Logging Configuration
LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
LOG_LEVEL = 'INFO'

# Automation Configuration
SCHEDULE_TIME = "02:00"  # Run at 2 AM
MONTHLY_DAY = 1  # Run on the 1st of each month
