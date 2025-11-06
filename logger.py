from config import LOG_DIR
import time
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Optional, Union

class Logger:
    def __init__(self, filename: Optional[str] = None, log_level: str = 'INFO', 
                 include_timestamp: bool = True, create_dir: bool = True):
        """
        Initialize an efficient logger with flexible configuration.
        
        Args:
            filename: Custom filename for the log file. If None, uses timestamp.
            log_level: Logging level ('DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL')
            include_timestamp: Whether to include timestamps in log messages
            create_dir: Whether to create the log directory if it doesn't exist
        """
        # Set up log directory
        self.log_dir = Path(LOG_DIR)
        if create_dir:
            self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Set filename
        if filename is None:
            timestamp = int(time.time())
            self.filename = self.log_dir / f"log_{timestamp}.txt"
        else:
            # Add .txt extension if not present
            if not filename.endswith(('.txt', '.log')):
                filename += '.txt'
            self.filename = self.log_dir / filename
        
        # Configure logging
        self.include_timestamp = include_timestamp
        self.logger = logging.getLogger(str(self.filename))
        self.logger.setLevel(getattr(logging, log_level.upper()))
        
        # Remove existing handlers to avoid duplicates
        self.logger.handlers.clear()
        
        # Create file handler
        file_handler = logging.FileHandler(self.filename, mode='a', encoding='utf-8')
        
        # Create formatter
        if include_timestamp:
            formatter = logging.Formatter(
                '%(asctime)s - %(levelname)s - %(message)s',
                datefmt='%Y-%m-%d %H:%M:%S'
            )
        else:
            formatter = logging.Formatter('%(levelname)s - %(message)s')
        
        file_handler.setFormatter(formatter)
        self.logger.addHandler(file_handler)
        
        # Also add console handler for immediate feedback
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        self.logger.addHandler(console_handler)
    
    def log(self, message: str, level: str = 'INFO'):
        """
        Log a message with specified level.
        
        Args:
            message: The message to log
            level: Log level ('DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL')
        """
        log_method = getattr(self.logger, level.lower())
        log_method(message)
    
    def debug(self, message: str):
        """Log a debug message."""
        self.logger.debug(message)
    
    def info(self, message: str):
        """Log an info message."""
        self.logger.info(message)
    
    def warning(self, message: str):
        """Log a warning message."""
        self.logger.warning(message)
    
    def error(self, message: str):
        """Log an error message."""
        self.logger.error(message)
    
    def critical(self, message: str):
        """Log a critical message."""
        self.logger.critical(message)
    
    def log_dict(self, data: dict, message: str = "Data log"):
        """
        Log dictionary data in a readable format.
        
        Args:
            data: Dictionary to log
            message: Optional message prefix
        """
        self.info(f"{message}:")
        for key, value in data.items():
            self.info(f"  {key}: {value}")
    
    def log_exception(self, exception: Exception, message: str = "Exception occurred"):
        """
        Log an exception with traceback.
        
        Args:
            exception: The exception to log
            message: Optional message prefix
        """
        self.logger.exception(f"{message}: {str(exception)}")
    
    def close(self):
        """Close all handlers and clean up resources."""
        for handler in self.logger.handlers[:]:
            handler.close()
            self.logger.removeHandler(handler)
    
    def get_log_path(self) -> str:
        """Return the full path to the log file."""
        return str(self.filename)
    
    def __enter__(self):
        """Context manager entry."""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit - clean up resources."""
        self.close()