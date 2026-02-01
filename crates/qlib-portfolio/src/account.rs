//! Account management.

use qlib_core::{Price, TradingDate};
use rust_decimal::Decimal;
use rust_decimal_macros::dec;
use serde::{Deserialize, Serialize};

/// Account configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AccountConfig {
    /// Initial cash balance.
    pub initial_cash: Price,
    /// Margin requirement (1.0 = no margin, 0.5 = 50% margin).
    pub margin_requirement: f64,
    /// Whether short selling is allowed.
    pub allow_short: bool,
    /// Maximum leverage allowed.
    pub max_leverage: f64,
}

impl Default for AccountConfig {
    fn default() -> Self {
        AccountConfig {
            initial_cash: Price::new(dec!(1000000)),
            margin_requirement: 1.0,
            allow_short: false,
            max_leverage: 1.0,
        }
    }
}

impl AccountConfig {
    /// Create a config with specified initial cash.
    pub fn with_cash(cash: f64) -> Self {
        AccountConfig {
            initial_cash: Price::from_f64(cash),
            ..Default::default()
        }
    }

    /// Enable margin trading.
    pub fn with_margin(mut self, margin: f64, max_leverage: f64) -> Self {
        self.margin_requirement = margin;
        self.max_leverage = max_leverage;
        self
    }

    /// Enable short selling.
    pub fn allow_shorts(mut self) -> Self {
        self.allow_short = true;
        self
    }
}

/// Account state snapshot.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AccountState {
    /// Available cash.
    pub cash: Price,
    /// Cash reserved for pending orders.
    pub reserved_cash: Price,
    /// Total portfolio value (cash + positions).
    pub portfolio_value: Price,
    /// Margin used.
    pub margin_used: Price,
    /// Current leverage.
    pub leverage: f64,
    /// Date of this state.
    pub date: TradingDate,
}

impl AccountState {
    /// Get buying power (cash available for new positions).
    pub fn buying_power(&self) -> Price {
        self.cash - self.reserved_cash
    }

    /// Get equity (portfolio value - margin used).
    pub fn equity(&self) -> Price {
        self.portfolio_value - self.margin_used
    }
}

/// Trading account with cash and margin management.
#[derive(Debug, Clone)]
pub struct Account {
    config: AccountConfig,
    cash: Price,
    reserved_cash: Price,
    margin_used: Price,
    total_deposits: Price,
    total_withdrawals: Price,
    total_commissions: Price,
    current_date: TradingDate,
}

impl Account {
    /// Create a new account with the given configuration.
    pub fn new(config: AccountConfig, start_date: TradingDate) -> Self {
        Account {
            cash: config.initial_cash,
            reserved_cash: Price::zero(),
            margin_used: Price::zero(),
            total_deposits: config.initial_cash,
            total_withdrawals: Price::zero(),
            total_commissions: Price::zero(),
            current_date: start_date,
            config,
        }
    }

    /// Create with default configuration.
    pub fn with_cash(cash: f64, start_date: TradingDate) -> Self {
        Self::new(AccountConfig::with_cash(cash), start_date)
    }

    /// Get current cash balance.
    pub fn cash(&self) -> Price {
        self.cash
    }

    /// Get available cash (excluding reserved).
    pub fn available_cash(&self) -> Price {
        self.cash - self.reserved_cash
    }

    /// Get reserved cash.
    pub fn reserved_cash(&self) -> Price {
        self.reserved_cash
    }

    /// Get configuration.
    pub fn config(&self) -> &AccountConfig {
        &self.config
    }

    /// Deposit cash into the account.
    pub fn deposit(&mut self, amount: Price) {
        self.cash = self.cash + amount;
        self.total_deposits = self.total_deposits + amount;
    }

    /// Withdraw cash from the account.
    pub fn withdraw(&mut self, amount: Price) -> bool {
        if self.available_cash() >= amount {
            self.cash = self.cash - amount;
            self.total_withdrawals = self.total_withdrawals + amount;
            true
        } else {
            false
        }
    }

    /// Reserve cash for a pending order.
    pub fn reserve(&mut self, amount: Price) -> bool {
        if self.available_cash() >= amount {
            self.reserved_cash = self.reserved_cash + amount;
            true
        } else {
            false
        }
    }

    /// Release reserved cash (order cancelled or executed).
    pub fn release_reserve(&mut self, amount: Price) {
        let release = if amount > self.reserved_cash {
            self.reserved_cash
        } else {
            amount
        };
        self.reserved_cash = self.reserved_cash - release;
    }

    /// Deduct cash for a purchase.
    pub fn deduct(&mut self, amount: Price, commission: Price) {
        self.cash = self.cash - amount - commission;
        self.total_commissions = self.total_commissions + commission;
    }

    /// Add cash from a sale.
    pub fn credit(&mut self, amount: Price, commission: Price) {
        self.cash = self.cash + amount - commission;
        self.total_commissions = self.total_commissions + commission;
    }

    /// Update margin used.
    pub fn update_margin(&mut self, margin: Price) {
        self.margin_used = margin;
    }

    /// Update current date.
    pub fn set_date(&mut self, date: TradingDate) {
        self.current_date = date;
    }

    /// Calculate buying power considering margin.
    pub fn buying_power(&self, leverage: f64) -> Price {
        let available = self.available_cash();
        let max_leverage = self.config.max_leverage.min(leverage);
        Price::new(available.as_decimal() * Decimal::try_from(max_leverage).unwrap_or(dec!(1)))
    }

    /// Get current state snapshot.
    pub fn state(&self, portfolio_value: Price) -> AccountState {
        let total_value = self.cash + portfolio_value;
        let leverage = if self.cash.as_decimal() > dec!(0) {
            (portfolio_value.as_decimal() / total_value.as_decimal())
                .to_string()
                .parse()
                .unwrap_or(0.0)
        } else {
            0.0
        };

        AccountState {
            cash: self.cash,
            reserved_cash: self.reserved_cash,
            portfolio_value: total_value,
            margin_used: self.margin_used,
            leverage,
            date: self.current_date,
        }
    }

    /// Get total commissions paid.
    pub fn total_commissions(&self) -> Price {
        self.total_commissions
    }

    /// Get net deposits (deposits - withdrawals).
    pub fn net_deposits(&self) -> Price {
        self.total_deposits - self.total_withdrawals
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rust_decimal_macros::dec;

    #[test]
    fn test_account_creation() {
        let date = TradingDate::new(2024, 1, 15).unwrap();
        let account = Account::with_cash(100000.0, date);

        assert_eq!(account.cash().as_decimal(), dec!(100000));
        assert_eq!(account.available_cash().as_decimal(), dec!(100000));
    }

    #[test]
    fn test_deposit_withdraw() {
        let date = TradingDate::new(2024, 1, 15).unwrap();
        let mut account = Account::with_cash(100000.0, date);

        account.deposit(Price::new(dec!(50000)));
        assert_eq!(account.cash().as_decimal(), dec!(150000));

        let success = account.withdraw(Price::new(dec!(30000)));
        assert!(success);
        assert_eq!(account.cash().as_decimal(), dec!(120000));

        // Try to withdraw more than available
        let fail = account.withdraw(Price::new(dec!(200000)));
        assert!(!fail);
        assert_eq!(account.cash().as_decimal(), dec!(120000));
    }

    #[test]
    fn test_reserve_release() {
        let date = TradingDate::new(2024, 1, 15).unwrap();
        let mut account = Account::with_cash(100000.0, date);

        // Reserve cash
        let success = account.reserve(Price::new(dec!(30000)));
        assert!(success);
        assert_eq!(account.available_cash().as_decimal(), dec!(70000));
        assert_eq!(account.cash().as_decimal(), dec!(100000)); // Total unchanged

        // Release reserve
        account.release_reserve(Price::new(dec!(30000)));
        assert_eq!(account.available_cash().as_decimal(), dec!(100000));
    }

    #[test]
    fn test_deduct_credit() {
        let date = TradingDate::new(2024, 1, 15).unwrap();
        let mut account = Account::with_cash(100000.0, date);

        // Buy (deduct)
        account.deduct(Price::new(dec!(10000)), Price::new(dec!(10)));
        assert_eq!(account.cash().as_decimal(), dec!(89990));
        assert_eq!(account.total_commissions().as_decimal(), dec!(10));

        // Sell (credit)
        account.credit(Price::new(dec!(11000)), Price::new(dec!(11)));
        assert_eq!(account.cash().as_decimal(), dec!(100979));
        assert_eq!(account.total_commissions().as_decimal(), dec!(21));
    }
}
