# FraudShield - AI-Powered Fraud Detection System

A comprehensive fraud detection system using machine learning to identify suspicious financial transactions in real-time. The system combines a Flask-based backend API with a React frontend dashboard for monitoring and analysis.

## Features

- **Real-time Fraud Detection**: Uses autoencoder neural networks to detect anomalous transactions
- **Adaptive Thresholds**: Per-user and per-category anomaly thresholds for personalized detection
- **Explainable AI (XAI)**: Provides feature-level explanations for flagged transactions
- **Interactive Dashboard**: React-based frontend for visualizing transactions and alerts
- **OTP-based Authentication**: Secure card authorization with two-factor authentication
- **Automatic Retraining**: Model adapts to new legitimate transaction patterns over time
- **Transaction History**: SQLite database for storing and querying transaction records
- **Email Notifications**: Gmail integration for alert notifications

## Project Structure

```
FYP-3.5/
├── Flask_api.py                      # Main Flask API server
├── train.py                          # Model training script
├── requirements.txt                  # Python dependencies
├── fraud_autoencoder_model.keras     # Trained ML model
├── preprocessor.pkl                  # Data preprocessing pipeline
├── transactions.db                   # SQLite database
├── legit_transactions.csv            # Training dataset
├── fraud-detection-dashboard/        # React frontend
│   ├── src/
│   ├── package.json
│   └── README.md
├── api_features.py                   # Feature extraction utilities
├── api_storage.py                    # Database operations
├── card_auth.py                      # Card authentication logic
├── card_management.py                # Card management utilities
├── dataset.py                        # Dataset handling
├── seed_db.py                        # Database seeding script
├── setup_cards_db.py                 # Card database setup
├── reorder_transactions_db.py        # Transaction reordering
└── test_model.py                     # Model testing utilities
```

## Prerequisites

- Python 3.8+
- Node.js 16+
- npm or yarn

## Installation

### Backend Setup

1. **Clone the repository**
   ```bash
   cd /home/xyrix/Documents/FYP-3.5
   ```

2. **Create a virtual environment**
   ```bash
   python3 -m venv myenv
   source myenv/bin/activate
   ```

3. **Install Python dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables** (optional, for email notifications)
   ```bash
   export GMAIL_ADDRESS="your-email@gmail.com"
   export GMAIL_APP_PASSWORD="your-app-password"
   ```

### Frontend Setup

1. **Navigate to the frontend directory**
   ```bash
   cd fraud-detection-dashboard
   ```

2. **Install Node.js dependencies**
   ```bash
   npm install
   ```

## Usage

### Training the Model

Before running the API, train the fraud detection model:

```bash
cd /home/xyrix/Documents/FYP-3.5
python train.py
```

This will:
- Train an autoencoder on legitimate transactions
- Save the model as `fraud_autoencoder_model.keras`
- Save the preprocessor as `preprocessor.pkl`
- Generate category thresholds in `category_thresholds.json`

### Seeding the Database

Populate the database with historical transactions:

```bash
python seed_db.py
```

### Running the Backend API

Start the Flask server:

```bash
python Flask_api.py
```

The API will be available at `http://localhost:5000`

### Running the Frontend Dashboard

In a new terminal:

```bash
cd fraud-detection-dashboard
npm start
```

The dashboard will be available at `http://localhost:3000`

## API Endpoints

The Flask API provides the following endpoints:

- `POST /predict` - Predict if a transaction is fraudulent
- `POST /transaction` - Submit a transaction for analysis
- `GET /transactions` - Retrieve transaction history
- `POST /auth/card` - Authenticate a card with OTP
- `POST /auth/verify-otp` - Verify OTP for card authorization
- `GET /stats` - Get system statistics
- `POST /retrain` - Trigger model retraining
- `GET /health` - Health check endpoint

## Configuration

Key configuration parameters in `Flask_api.py`:

- `ADAPTIVE_PERCENTILE`: Percentile for anomaly threshold (default: 95)
- `RETRAIN_EVERY_N_LEGIT_TXNS`: Retraining frequency (default: 5)
- `RETRAIN_MIN_INTERVAL_DAYS`: Minimum days between retraining (default: 7)
- `OTP_EXPIRY_SECONDS`: OTP validity duration (default: 60)

## Model Architecture

The fraud detection model uses an autoencoder neural network:

- Input layer: Matches feature dimension after preprocessing
- Encoder: 64 → 32 → 16 neurons (ReLU activation)
- Decoder: 16 → 32 → 64 neurons (ReLU activation)
- Output layer: Matches input dimension (linear activation)

The model is trained on legitimate transactions only and flags transactions with high reconstruction errors as potential fraud.

## Database Schema

The SQLite database contains a `transactions` table with fields:

- Transaction details (amount, timestamp, channel, payment method)
- User and merchant information
- Device and location data
- Reconstruction error and anomaly scores
- Fraud flags and confirmation status

## Troubleshooting

### Model Not Found Error
Ensure you run `python train.py` before starting the API to generate the model files.

### Database Connection Error
Run `python seed_db.py` to initialize the database with the required schema.

### Frontend API Connection Error
Ensure the Flask API is running on port 5000 and CORS is properly configured.

### Email Notifications Not Working
Set the `GMAIL_ADDRESS` and `GMAIL_APP_PASSWORD` environment variables with valid Gmail credentials.

## Development

### Adding New Features

1. Add new API endpoints in `Flask_api.py`
2. Update the frontend in `fraud-detection-dashboard/src/`
3. Modify the model architecture in `train.py` if needed

### Testing

The system includes a Shopify-style storefront client for testing the fraud detection system:

1. **Start the backend API**
   ```bash
   python Flask_api.py --host 127.0.0.1 --port 5000
   ```

2. **Start the storefront client** (in a new terminal)
   ```bash
   cd storefront-client
   python -m http.server 5501
   ```

3. **Open in browser**
   ```
   http://localhost:5501
   ```

The storefront client provides:
- Product selection and cart management
- Realistic checkout form with card details
- Layer 1: Card authentication with OTP verification
- Layer 2: Fraud prediction model analysis
- Transaction result display with anomaly scores

This frontend is separate from the main dashboard and is specifically designed for end-to-end testing of the fraud detection pipeline.

## License

This project is part of a Final Year Project (FYP) for academic purposes.

## Contact

For questions or issues, please refer to the project documentation or contact the development team.
