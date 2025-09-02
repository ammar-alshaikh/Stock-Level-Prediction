
import logging
import sys
import time
import schedule
import json
import os
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
import traceback

# Import the core modules
from airtable_client import AirtableClient
from data_processor import DataProcessor
from forecasting_simplified import ForecastingEngine, StockCalculator
import config

# Setup logging
logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL),
    format=config.LOG_FORMAT,
    handlers=[
        logging.FileHandler(f"stock_prediction_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


class StockLevelPipeline:
    """Main pipeline for stock level prediction and updates"""
    
    def __init__(self):
        """Initialize pipeline components"""
        self.airtable_client = AirtableClient()
        self.data_processor = DataProcessor()
        self.forecasting_engine = ForecastingEngine()
        self.stock_calculator = StockCalculator()
        
        # Pipeline state
        self.pipeline_stats = {
            'start_time': None,
            'end_time': None,
            'status': 'initialized',
            'skus_processed': 0,
            'skus_updated': 0,
            'errors': []
        }
    
    def run_pipeline(self) -> bool:
        """Run the complete stock level prediction pipeline"""
        logger.info("=== Starting AI Stock Level Prediction Pipeline ===")
        self.pipeline_stats['start_time'] = datetime.utcnow()
        self.pipeline_stats['status'] = 'running'
        
        try:
            # Step 1: Test Airtable connection
            if not self._test_connections():
                return False
            
            # Step 2: Fetch consumption data
            consumption_data = self._fetch_consumption_data()
            if not consumption_data:
                return False
            
            # Step 3: Process consumption data
            processed_data, sku_stats = self._process_consumption_data(consumption_data)
            if not processed_data:
                return False
            
            # Step 4: Generate forecasts
            forecast_results = self._generate_forecasts(processed_data, sku_stats)
            if not forecast_results:
                return False
            
            # Step 5: Calculate stock levels
            stock_levels = self._calculate_stock_levels(forecast_results)
            if not stock_levels:
                return False
            
            # Step 6: Generate final report (NO automatic Airtable update)
            self._generate_final_report(stock_levels, sku_stats, forecast_results)
            
            self.pipeline_stats['status'] = 'completed'
            logger.info("=== Pipeline completed successfully ===")
            return True
            
        except Exception as e:
            error_msg = f"Pipeline execution error: {str(e)}"
            logger.error(error_msg)
            self.pipeline_stats['status'] = 'failed'
            self.pipeline_stats['errors'].append(error_msg)
            return False
    
    def _test_connections(self) -> bool:
        """Test Airtable connection"""
        logger.info("Testing Airtable connection...")
        try:
            if self.airtable_client.test_connection():
                logger.info("Airtable connection successful")
                return True
            else:
                logger.error("Airtable connection failed")
                return False
        except Exception as e:
            logger.error(f"Connection test error: {str(e)}")
            return False
    
    def _fetch_consumption_data(self) -> List[Dict[str, Any]]:
        """Fetch consumption data from Airtable"""
        logger.info("Fetching consumption data...")
        try:
            data = self.airtable_client.get_consumption_data()
            logger.info(f"Retrieved {len(data)} consumption records")
            return data
        except Exception as e:
            logger.error(f"Error fetching consumption data: {str(e)}")
            return []
    
    def _process_consumption_data(self, consumption_data: List[Dict[str, Any]]) -> tuple:
        """Process consumption data"""
        logger.info("Processing consumption data...")
        try:
            # Process data
            sku_data = self.data_processor.process_consumption_data(consumption_data)
            
            # Filter to training data
            filtered_data = self.data_processor.filter_training_data(sku_data)
            
            # Calculate statistics
            sku_stats = self.data_processor.calculate_statistics(filtered_data)
            
            logger.info(f"Processed {len(filtered_data)} SKUs with sufficient data")
            return filtered_data, sku_stats
            
        except Exception as e:
            logger.error(f"Error processing consumption data: {str(e)}")
            return {}, {}
    
    def _generate_forecasts(self, processed_data: Dict[str, Any], sku_stats: Dict[str, Any]) -> Dict[str, Any]:
        """Generate forecasts"""
        logger.info("Generating forecasts...")
        try:
            forecast_results = self.forecasting_engine.forecast_demand(processed_data, sku_stats)
            logger.info(f"Generated forecasts for {len(forecast_results)} SKUs")
            return forecast_results
        except Exception as e:
            logger.error(f"Error generating forecasts: {str(e)}")
            return {}
    
    def _calculate_stock_levels(self, forecast_results: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Calculate stock levels"""
        logger.info("Calculating stock levels...")
        try:
            stock_levels = self.stock_calculator.calculate_stock_levels(forecast_results)
            logger.info(f"Calculated stock levels for {len(stock_levels)} SKUs")
            return stock_levels
        except Exception as e:
            logger.error(f"Error calculating stock levels: {str(e)}")
            return []
    
    def _update_stock_levels(self, stock_levels: List[Dict[str, Any]]) -> bool:
        """Update stock levels in Airtable"""
        logger.info("Updating stock levels in Airtable...")
        try:
            success = self.airtable_client.upsert_stock_levels(stock_levels)
            if success:
                logger.info("Stock levels updated successfully")
                return True
            else:
                logger.error("Failed to update stock levels")
                return False
        except Exception as e:
            logger.error(f"Error updating stock levels: {str(e)}")
            return False
    
    def _generate_final_report(self, stock_levels: List[Dict[str, Any]], sku_stats: Dict[str, Any], forecast_results: Dict[str, Any]):
        """Generate final report"""
        logger.info("Generating final report...")
        
        # Count methods used
        prophet_count = sum(1 for result in forecast_results.values() if result.get('method') == 'prophet')
        fallback_count = len(forecast_results) - prophet_count
        
        # Calculate average confidence
        confidences = [result.get('confidence', 0) for result in forecast_results.values()]
        avg_confidence = sum(confidences) / len(confidences) if confidences else 0
        
        logger.info(f"Final Report:")
        logger.info(f"   - SKUs Processed: {len(stock_levels)}")
        logger.info(f"   - Prophet Forecasts: {prophet_count}")
        logger.info(f"   - Fallback Forecasts: {fallback_count}")
        logger.info(f"   - Average Confidence: {avg_confidence:.2%}")
        
        # Save report to file
        report = {
            'timestamp': datetime.now().isoformat(),
            'skus_processed': len(stock_levels),
            'prophet_forecasts': prophet_count,
            'fallback_forecasts': fallback_count,
            'average_confidence': avg_confidence,
            'stock_levels': stock_levels
        }
        
        with open(f"stock_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json", 'w') as f:
            json.dump(report, f, indent=2, default=str)


class StockLevelScheduler:
    """Simple scheduler for automated runs"""
    
    def __init__(self):
        """Initialize scheduler"""
        self.pipeline = None
    
    def schedule_monthly_run(self):
        """Schedule monthly pipeline runs"""
        logger.info(f"Scheduling monthly runs at {config.SCHEDULE_TIME} on day {config.MONTHLY_DAY}")
        
        # Schedule monthly run
        schedule.every().month.at(config.SCHEDULE_TIME).do(self._run_scheduled_pipeline)
        logger.info("Monthly schedule configured successfully")
    
    def _run_scheduled_pipeline(self):
        """Run the pipeline as a scheduled job"""
        logger.info("=== SCHEDULED PIPELINE RUN STARTING ===")
        
        try:
            self.pipeline = StockLevelPipeline()
            success = self.pipeline.run_pipeline()
            
            if success:
                logger.info("Scheduled pipeline run completed successfully")
            else:
                logger.error("Scheduled pipeline run failed")
                
        except Exception as e:
            logger.error(f"Scheduled pipeline run error: {str(e)}")
        
        logger.info("=== SCHEDULED PIPELINE RUN COMPLETED ===")
    
    def run_scheduler(self):
        """Run the scheduler loop"""
        logger.info("Starting scheduler loop...")
        
        try:
            while True:
                schedule.run_pending()
                time.sleep(60)  # Check every minute
                
        except KeyboardInterrupt:
            logger.info("Scheduler interrupted by user")
        except Exception as e:
            logger.error(f"Scheduler error: {str(e)}")
            raise
    
    def run_once(self) -> bool:
        """Run the pipeline once immediately"""
        logger.info("Running pipeline once...")
        
        try:
            self.pipeline = StockLevelPipeline()
            success = self.pipeline.run_pipeline()
            return success
            
        except Exception as e:
            logger.error(f"One-time pipeline run error: {str(e)}")
            return False


def main():
    """Main function"""
    import argparse
    
    parser = argparse.ArgumentParser(description='AI Stock Level Prediction System')
    parser.add_argument('--run-once', action='store_true', help='Run pipeline once and exit')
    parser.add_argument('--schedule', action='store_true', help='Start scheduled monthly runs')
    parser.add_argument('--test', action='store_true', help='Test Airtable connection only')
    
    args = parser.parse_args()
    
    if args.test:
        # Test connection only
        client = AirtableClient()
        if client.test_connection():
            print("Airtable connection successful")
            return 0
        else:
            print("Airtable connection failed")
            return 1
    
    elif args.run_once:
        # Run once
        pipeline = StockLevelPipeline()
        success = pipeline.run_pipeline()
        return 0 if success else 1
    
    elif args.schedule:
        # Start scheduler
        scheduler = StockLevelScheduler()
        scheduler.schedule_monthly_run()
        scheduler.run_scheduler()
        return 0
    
    else:
        # Default: run once
        print("🚀 AI Stock Level Prediction System")
        print("Running pipeline once...")
        pipeline = StockLevelPipeline()
        success = pipeline.run_pipeline()
        return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
