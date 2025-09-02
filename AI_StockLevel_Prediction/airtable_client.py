"""
Airtable client for reading consumption data and updating stock levels
"""
import logging
from typing import List, Dict, Any, Optional
from datetime import datetime
import time
from pyairtable import Api
from pyairtable.formulas import match
import config

logger = logging.getLogger(__name__)


class AirtableClient:
    """Client for interacting with Airtable API"""
    
    def __init__(self):
        """Initialize Airtable client with configuration"""
        self.api = Api(config.AIRTABLE_TOKEN)
        self.base = self.api.base(config.AIRTABLE_BASE_ID)
        self.consumption_table = self.base.table(config.CONSUMPTION_TABLE)
        self.stock_level_table = self.base.table(config.STOCK_LEVEL_TABLE)
        
    def get_consumption_data(self) -> List[Dict[str, Any]]:
        """
        Retrieve all consumption history records from Airtable
        
        Returns:
            List of consumption records with SKU, Date, and Quantity
        """
        logger.info("Fetching consumption data from Airtable")
        
        try:
            # Get all records with pagination handling
            records = []
            for page in self.consumption_table.iterate():
                records.extend(page)
            
            logger.info(f"Retrieved {len(records)} consumption records")
            
            # Extract and clean data
            consumption_data = []
            for record in records:
                fields = record.get('fields', {})
                
                # Validate required fields
                if all(field in fields for field in ['SKU', 'Date', 'Quantity']):
                    consumption_data.append({
                        'SKU': fields['SKU'],
                        'Date': fields['Date'],
                        'Quantity': fields['Quantity']
                    })
                else:
                    logger.warning(f"Skipping record with missing fields: {record['id']}")
            
            logger.info(f"Processed {len(consumption_data)} valid consumption records")
            return consumption_data
            
        except Exception as e:
            logger.error(f"Error fetching consumption data: {str(e)}")
            raise
    
    def upsert_stock_levels(self, stock_levels: List[Dict[str, Any]]) -> bool:
        """
        Replace all stock level records to ensure they appear at the top
        
        Args:
            stock_levels: List of stock level records to upsert
            
        Returns:
            True if successful, False otherwise
        """
        logger.info(f"Replacing all stock level records with {len(stock_levels)} new records")
        
        try:
            # Step 1: Delete all existing records to clear the table
            logger.info("Clearing existing stock level records...")
            existing_records = self.stock_level_table.all()
            for record in existing_records:
                try:
                    self.stock_level_table.delete(record['id'])
                    time.sleep(0.1)  # Rate limiting
                except Exception as e:
                    logger.warning(f"Could not delete record {record.get('id', 'unknown')}: {str(e)}")
            
            logger.info(f"Deleted {len(existing_records)} existing records")
            
            # Step 2: Create new records (they will appear at the top)
            logger.info("Creating new stock level records...")
            success_count = 0
            error_count = 0
            
            for stock_level in stock_levels:
                try:
                    record_data = {
                        'SKU': stock_level['SKU'],
                        'MinLevel': stock_level['MinLevel'],
                        'MaxLevel': stock_level['MaxLevel'],
                        'LastUpdated': datetime.now().strftime('%Y-%m-%d')
                    }
                    
                    # Create new record (will appear at top)
                    self.stock_level_table.create(record_data)
                    logger.debug(f"Created stock level for SKU: {stock_level['SKU']}")
                    
                    success_count += 1
                    
                    # Rate limiting - be respectful to Airtable API
                    time.sleep(0.2)  # 200ms delay between requests
                    
                except Exception as e:
                    logger.error(f"Error creating stock level for SKU {stock_level['SKU']}: {str(e)}")
                    error_count += 1
                    continue
            
            logger.info(f"Stock level replacement completed: {success_count} successful, {error_count} errors")
            return error_count == 0
            
        except Exception as e:
            logger.error(f"Error during stock level replacement: {str(e)}")
            return False
    
    def get_existing_stock_levels(self) -> Dict[str, Dict[str, Any]]:
        """
        Get existing stock levels for comparison
        
        Returns:
            Dictionary mapping SKU to stock level data
        """
        logger.info("Fetching existing stock levels")
        
        try:
            records = []
            for page in self.stock_level_table.iterate():
                records.extend(page)
            
            stock_levels = {}
            for record in records:
                fields = record.get('fields', {})
                if 'SKU' in fields:
                    stock_levels[fields['SKU']] = {
                        'MinLevel': fields.get('MinLevel'),
                        'MaxLevel': fields.get('MaxLevel'),
                        'LastUpdated': fields.get('LastUpdated')
                    }
            
            logger.info(f"Retrieved {len(stock_levels)} existing stock level records")
            return stock_levels
            
        except Exception as e:
            logger.error(f"Error fetching existing stock levels: {str(e)}")
            return {}
    
    def test_connection(self) -> bool:
        """
        Test connection to Airtable
        
        Returns:
            True if connection is successful, False otherwise
        """
        try:
            # Try to fetch a small sample of data
            sample = self.consumption_table.first()
            logger.info("Airtable connection test successful")
            return True
        except Exception as e:
            logger.error(f"Airtable connection test failed: {str(e)}")
            return False
