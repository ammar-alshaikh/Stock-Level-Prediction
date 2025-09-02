"""
Web UI for AI Stock Level Prediction System
"""
from flask import Flask, render_template, request, jsonify, redirect, url_for
import pandas as pd
from datetime import datetime, timedelta
import json
import logging

from airtable_client import AirtableClient
from data_processor import DataProcessor
from forecasting_simplified import ForecastingEngine, StockCalculator
import config

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Global variables to store current data
current_consumption_data = []
current_stock_levels = []
current_monthly_consumption = {}


def fetch_and_process_data():
    """Fetch data from Airtable and process it"""
    global current_consumption_data, current_stock_levels, current_monthly_consumption
    
    try:
        # Initialize components
        airtable_client = AirtableClient()
        data_processor = DataProcessor()
        forecasting_engine = ForecastingEngine()
        stock_calculator = StockCalculator()
        
        # Test connection
        if not airtable_client.test_connection():
            logger.error("Airtable connection failed")
            return False
        
        # Fetch consumption data
        logger.info("Fetching consumption data...")
        consumption_data = airtable_client.get_consumption_data()
        if not consumption_data:
            logger.error("No consumption data found")
            return False
        
        current_consumption_data = consumption_data
        logger.info(f"Retrieved {len(consumption_data)} consumption records")
        
        # Process consumption data
        logger.info("Processing consumption data...")
        sku_data = data_processor.process_consumption_data(consumption_data)
        
        # Filter to training data
        filtered_data = data_processor.filter_training_data(sku_data)
        
        # Calculate statistics
        sku_stats = data_processor.calculate_statistics(filtered_data)
        
        # Generate forecasts
        logger.info("Generating forecasts...")
        forecast_results = forecasting_engine.forecast_demand(filtered_data, sku_stats)
        
        # Calculate stock levels
        logger.info("Calculating stock levels...")
        stock_levels = stock_calculator.calculate_stock_levels(forecast_results)
        
        current_stock_levels = stock_levels
        
        # Calculate monthly consumption for each SKU
        current_monthly_consumption = {}
        for sku in sku_data.keys():
            monthly_total = 0
            for record in consumption_data:
                if record['SKU'] == sku:
                    # Check if record is from current month
                    record_date = datetime.strptime(record['Date'], '%Y-%m-%d')
                    if record_date.month == datetime.now().month and record_date.year == datetime.now().year:
                        monthly_total += record['Quantity']
            current_monthly_consumption[sku] = monthly_total
        
        logger.info("Data processing completed successfully")
        return True
        
    except Exception as e:
        logger.error(f"Error processing data: {str(e)}")
        return False


@app.route('/')
def index():
    """Main page showing consumption history and stock levels"""
    return render_template('index.html')


@app.route('/api/data')
def get_data():
    """API endpoint to get all data"""
    try:
        # Fetch fresh data if not available
        if not current_consumption_data:
            if not fetch_and_process_data():
                return jsonify({'error': 'Failed to fetch data'}), 500
        
        # Prepare consumption history data
        consumption_df = pd.DataFrame(current_consumption_data)
        consumption_df['Date'] = pd.to_datetime(consumption_df['Date'])
        consumption_df = consumption_df.sort_values(['SKU', 'Date'], ascending=[True, False])
        
        # Convert to list for JSON
        consumption_list = []
        for _, row in consumption_df.iterrows():
            consumption_list.append({
                'SKU': row['SKU'],
                'Date': row['Date'].strftime('%Y-%m-%d'),
                'Quantity': int(row['Quantity'])
            })
        
        # Prepare stock levels data
        stock_levels_list = []
        for stock_level in current_stock_levels:
            sku = stock_level['SKU']
            monthly_consumed = current_monthly_consumption.get(sku, 0)
            
            stock_levels_list.append({
                'SKU': sku,
                'MinLevel': stock_level['MinLevel'],
                'MaxLevel': stock_level['MaxLevel'],
                'DailyForecast': stock_level['DailyForecast'],
                'DailyStd': stock_level['DailyStd'],
                'SafetyStock': stock_level['SafetyStock'],
                'CycleStock': stock_level['CycleStock'],
                'Method': stock_level['Method'],
                'Confidence': stock_level['Confidence'],
                'MonthlyConsumed': monthly_consumed
            })
        
        return jsonify({
            'consumption_history': consumption_list,
            'stock_levels': stock_levels_list,
            'last_updated': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        })
        
    except Exception as e:
        logger.error(f"Error getting data: {str(e)}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/update_stock_level', methods=['POST'])
def update_stock_level():
    """API endpoint to update stock level values"""
    try:
        data = request.get_json()
        sku = data.get('sku')
        field = data.get('field')  # 'MinLevel' or 'MaxLevel'
        value = int(data.get('value'))
        
        # Validate value
        if value < 1:
            return jsonify({'error': 'Value must be at least 1'}), 400
        
        if field == 'MaxLevel':
            # Find current min level for this SKU
            current_min = next((item['MinLevel'] for item in current_stock_levels if item['SKU'] == sku), 1)
            if value <= current_min:
                return jsonify({'error': 'Max level must be greater than min level'}), 400
        
        # Update the value
        for stock_level in current_stock_levels:
            if stock_level['SKU'] == sku:
                stock_level[field] = value
                break
        
        logger.info(f"Updated {field} for SKU {sku} to {value}")
        return jsonify({'success': True, 'message': f'{field} updated successfully'})
        
    except Exception as e:
        logger.error(f"Error updating stock level: {str(e)}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/post_to_airtable', methods=['POST'])
def post_to_airtable():
    """API endpoint to post stock levels to Airtable - ONLY place that writes to Airtable"""
    try:
        # Validate that we have stock levels
        if not current_stock_levels:
            logger.error(f"No stock levels available. Current count: {len(current_stock_levels)}")
            return jsonify({'error': 'No stock levels to post. Please refresh data first.'}), 400
        
        logger.info(f"Attempting to post {len(current_stock_levels)} stock levels to Airtable")
        logger.info(f"Stock levels: {current_stock_levels}")
        
        # Prepare data for Airtable (only the essential fields)
        airtable_data = []
        for stock_level in current_stock_levels:
            airtable_data.append({
                'SKU': stock_level['SKU'],
                'MinLevel': stock_level['MinLevel'],
                'MaxLevel': stock_level['MaxLevel']
            })
        
        logger.info(f"Prepared Airtable data: {airtable_data}")
        
        # Post to Airtable
        airtable_client = AirtableClient()
        success = airtable_client.upsert_stock_levels(airtable_data)
        
        if success:
            logger.info(f"Successfully posted {len(airtable_data)} stock levels to Airtable")
            return jsonify({
                'success': True, 
                'message': f'Successfully posted {len(airtable_data)} stock levels to Airtable'
            })
        else:
            logger.error("Failed to post stock levels to Airtable")
            return jsonify({'error': 'Failed to post to Airtable'}), 500
        
    except Exception as e:
        logger.error(f"Error posting to Airtable: {str(e)}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/refresh')
def refresh_data():
    """API endpoint to refresh data from Airtable"""
    try:
        if fetch_and_process_data():
            return jsonify({'success': True, 'message': 'Data refreshed successfully'})
        else:
            return jsonify({'error': 'Failed to refresh data'}), 500
    except Exception as e:
        logger.error(f"Error refreshing data: {str(e)}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/debug')
def debug_data():
    """Debug endpoint to check current data state"""
    try:
        return jsonify({
            'consumption_data_count': len(current_consumption_data),
            'stock_levels_count': len(current_stock_levels),
            'monthly_consumption_count': len(current_monthly_consumption),
            'stock_levels': current_stock_levels[:3] if current_stock_levels else [],  # First 3 for debugging
            'last_updated': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        })
    except Exception as e:
        logger.error(f"Error in debug endpoint: {str(e)}")
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    # Fetch initial data
    logger.info("Starting web UI and fetching initial data...")
    if fetch_and_process_data():
        logger.info(f"Initial data loaded successfully. Stock levels: {len(current_stock_levels)}")
    else:
        logger.error("Failed to load initial data. Web UI will start but may not have data.")
    
    # Run the Flask app
    logger.info("Starting Flask web server...")
    app.run(debug=True, host='0.0.0.0', port=5000)
