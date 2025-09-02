
import logging
from typing import Dict, List, Any
from datetime import datetime, timedelta
import pandas as pd
import numpy as np

import config

logger = logging.getLogger(__name__)


class DataProcessor:
    """Process consumption data for forecasting"""
    
    def __init__(self):
        """Initialize data processor"""
        pass
    
    def process_consumption_data(self, raw_data: List[Dict[str, Any]]) -> Dict[str, pd.DataFrame]:
        """
        Process raw consumption data into time series per SKU
        
        Args:
            raw_data: Raw consumption data from Airtable
            
        Returns:
            Dictionary mapping SKU to processed DataFrame
        """
        logger.info("Processing consumption data")
        
        if not raw_data:
            logger.warning("No consumption data provided")
            return {}
        
        # Convert to DataFrame
        df = pd.DataFrame(raw_data)
        
        # Convert Date column to datetime
        df['Date'] = pd.to_datetime(df['Date'])
        
        # Ensure Quantity is numeric
        df['Quantity'] = pd.to_numeric(df['Quantity'], errors='coerce').fillna(0)
        
        # Group by SKU
        sku_data = {}
        skus = df['SKU'].unique()
        
        logger.info(f"Processing {len(skus)} unique SKUs")
        
        for sku in skus:
            sku_df = df[df['SKU'] == sku].copy()
            
            # Process individual SKU data
            processed_df = self._process_sku_data(sku, sku_df)
            
            if processed_df is not None and len(processed_df) > 0:
                sku_data[sku] = processed_df
            else:
                logger.warning(f"No valid data for SKU: {sku}")
        
        logger.info(f"Successfully processed {len(sku_data)} SKUs")
        return sku_data
    
    def _process_sku_data(self, sku: str, sku_df: pd.DataFrame) -> pd.DataFrame:
        """
        Process data for a single SKU
        
        Args:
            sku: SKU identifier
            sku_df: DataFrame with consumption data for this SKU
            
        Returns:
            Processed DataFrame with continuous date series
            
        Note:
            Multiple entries for the same date are summed up (not just latest kept)
            This represents total daily consumption from multiple employees/shifts
        """
        try:
            # Sort by date
            sku_df = sku_df.sort_values('Date')
            
            # Check for duplicate dates before summing
            duplicate_dates = sku_df['Date'].duplicated().sum()
            if duplicate_dates > 0:
                logger.info(f"SKU {sku}: Found {duplicate_dates} duplicate dates, summing quantities")
            
            # Sum up quantities for the same date (multiple employees using same product)
            sku_df = sku_df.groupby('Date')['Quantity'].sum().reset_index()
            
            # Get date range
            min_date = sku_df['Date'].min()
            max_date = sku_df['Date'].max()
            
            # Create continuous date range
            date_range = pd.date_range(start=min_date, end=max_date, freq='D')
            
            # Create complete DataFrame with all dates
            complete_df = pd.DataFrame({
                'ds': date_range,  # Prophet expects 'ds' column for dates
                'y': 0  # Prophet expects 'y' column for values
            })
            
            # Merge with actual consumption data
            sku_df_renamed = sku_df[['Date', 'Quantity']].rename(columns={'Date': 'ds', 'Quantity': 'y'})
            
            # Merge and fill missing dates with 0
            result_df = complete_df.merge(sku_df_renamed, on='ds', how='left', suffixes=('', '_actual'))
            result_df['y'] = result_df['y_actual'].fillna(0)
            result_df = result_df[['ds', 'y']]
            
            # Ensure non-negative values
            result_df['y'] = result_df['y'].clip(lower=0)
            
            logger.debug(f"SKU {sku}: {len(result_df)} days of data from {min_date} to {max_date}")
            
            return result_df
            
        except Exception as e:
            logger.error(f"Error processing SKU {sku}: {str(e)}")
            return None
    
    def filter_training_data(self, sku_data: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
        """
        Filter data to last 12 months for training
        
        Args:
            sku_data: Dictionary of SKU DataFrames
            
        Returns:
            Filtered data for training
        """
        logger.info("Filtering training data to last 12 months")
        
        # Calculate cutoff date (12 months ago)
        cutoff_date = datetime.now() - timedelta(days=365)
        
        filtered_data = {}
        
        for sku, df in sku_data.items():
            # Filter to last 12 months
            filtered_df = df[df['ds'] >= cutoff_date].copy()
            
            if len(filtered_df) >= config.MIN_DATA_DAYS:
                filtered_data[sku] = filtered_df
                logger.debug(f"SKU {sku}: {len(filtered_df)} days of training data")
            else:
                logger.warning(f"SKU {sku}: Insufficient data ({len(filtered_df)} days < {config.MIN_DATA_DAYS} required)")
        
        logger.info(f"Filtered to {len(filtered_data)} SKUs with sufficient data")
        return filtered_data
    
    def calculate_statistics(self, sku_data: Dict[str, pd.DataFrame]) -> Dict[str, Dict[str, float]]:
        """
        Calculate basic statistics for each SKU
        
        Args:
            sku_data: Dictionary of SKU DataFrames
            
        Returns:
            Dictionary of statistics per SKU
        """
        logger.info("Calculating consumption statistics")
        
        stats = {}
        
        for sku, df in sku_data.items():
            try:
                consumption = df['y']
                
                # Calculate statistics
                sku_stats = {
                    'mean': float(consumption.mean()),
                    'std': float(consumption.std()),
                    'min': float(consumption.min()),
                    'max': float(consumption.max()),
                    'total_days': len(df),
                    'non_zero_days': int((consumption > 0).sum()),
                    'total_consumption': float(consumption.sum()),
                    'rolling_90_mean': float(consumption.tail(config.FALLBACK_ROLLING_DAYS).mean()) if len(consumption) >= config.FALLBACK_ROLLING_DAYS else float(consumption.mean())
                }
                
                stats[sku] = sku_stats
                logger.debug(f"SKU {sku}: mean={sku_stats['mean']:.2f}, std={sku_stats['std']:.2f}")
                
            except Exception as e:
                logger.error(f"Error calculating statistics for SKU {sku}: {str(e)}")
                continue
        
        logger.info(f"Calculated statistics for {len(stats)} SKUs")
        return stats
    
    def validate_data_quality(self, sku_data: Dict[str, pd.DataFrame]) -> Dict[str, List[str]]:
        """
        Validate data quality and return issues
        
        Args:
            sku_data: Dictionary of SKU DataFrames
            
        Returns:
            Dictionary mapping SKU to list of quality issues
        """
        logger.info("Validating data quality")
        
        quality_issues = {}
        
        for sku, df in sku_data.items():
            issues = []
            
            try:
                # Check for negative values
                if (df['y'] < 0).any():
                    issues.append("Contains negative consumption values")
                
                # Check for extremely high values (outliers)
                q99 = df['y'].quantile(0.99)
                q01 = df['y'].quantile(0.01)
                if q99 > 0 and (df['y'] > q99 * 10).any():
                    issues.append("Contains potential outliers (>10x 99th percentile)")
                
                # Check for data sparsity
                non_zero_ratio = (df['y'] > 0).mean()
                if non_zero_ratio < 0.1:
                    issues.append(f"Very sparse data ({non_zero_ratio:.1%} non-zero days)")
                
                # Check for sufficient recent data
                recent_data = df.tail(30)
                if recent_data['y'].sum() == 0:
                    issues.append("No consumption in last 30 days")
                
                if issues:
                    quality_issues[sku] = issues
                    logger.debug(f"SKU {sku}: {len(issues)} quality issues")
                
            except Exception as e:
                logger.error(f"Error validating SKU {sku}: {str(e)}")
                quality_issues[sku] = [f"Validation error: {str(e)}"]
        
        if quality_issues:
            logger.warning(f"Data quality issues found for {len(quality_issues)} SKUs")
        else:
            logger.info("No major data quality issues found")
        
        return quality_issues
