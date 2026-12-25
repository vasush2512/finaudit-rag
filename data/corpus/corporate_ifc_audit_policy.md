<!-- page: 1 -->
# Corporate Internal Financial Controls (IFC) & FinTech Audit Policy SOP

> Reference standard operating procedure for Internal Financial Controls over Financial Reporting (ICFR), Segregation of Duties (SoD), and automated audit trails under Companies Act Section 134(5)(e).

## 1. Segregation of Duties (SoD) & Maker-Checker Controls
Every financial disbursement, vendor payout, ledger adjustment, or refund exceeding ₹25,000 must enforce strict Maker-Checker dual authorization.
The employee who initiates a payout or creates a vendor master record (Maker) is strictly prohibited from approving or releasing the payment (Checker).
Payments exceeding ₹5,00,000 require three-tier sign-off: Finance Manager verification, VP Finance approval, and automated bank-beneficiary name validation prior to NEFT/RTGS release.

## 2. Mandatory Edit-Log Audit Trail (MCA Rule 3(1))
Under Companies (Accounts) Amendment Rules, every company using accounting software for maintaining books of account must enable a continuous, tamper-evident audit trail (edit log) recording every transaction creation, modification, or deletion with user ID, timestamp, and before/after values.
Disabling the accounting software audit trail feature at any point during the financial year is strictly prohibited and triggers mandatory qualified reporting by statutory auditors.
Audit logs must be preserved in immutable read-only storage for a minimum of 8 financial years under Section 128 of the Companies Act, 2013.

<!-- page: 2 -->
## 3. Financial Precision, Reconciliation & Materiality Thresholds
All monetary calculations in financial backend software must use fixed-point arbitrary-precision arithmetic (`Decimal`) rather than binary floating-point (`float`) to prevent rounding drift in ledger balances.
Daily three-way reconciliation must be executed automatically between internal ledger entries, payment gateway settlement reports, and bank statements; any variance exceeding ₹500 or 0.05% of daily volume triggers a Priority-1 Finance Ops alert within 2 hours.
Statutory materiality for quarterly financial misstatement review is set at 0.5% of quarterly revenue or ₹10,00,000, whichever is lower.

## 4. Access Reviews & Quarterly Audit Evidence
User access privileges to production financial databases, ERP modules, and payment API keys must undergo documented quarterly User Access Reviews (UAR) approved by the CISO and Financial Controller.
Access for terminated or transferred employees must be revoked within 4 hours of HR offboarding notification.
