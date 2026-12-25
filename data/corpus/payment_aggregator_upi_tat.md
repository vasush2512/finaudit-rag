<!-- page: 1 -->
# Payment Aggregator (PA), Escrow Settlement & UPI Dispute TAT Reference

> Educational compliance reference covering RBI Payment Aggregator guidelines, escrow settlement timelines, and NPCI UPI auto-reversal compensation rules.

## 1. Payment Aggregator Net-Worth & Escrow Accounts
Non-bank Payment Aggregators (PAs) require RBI authorization and must maintain a minimum net worth of ₹15 crore at the time of application, rising to ₹25 crore by the end of the third financial year after authorization, and maintained at ₹25 crore thereafter.
All funds collected from customers by a Payment Aggregator must be maintained exclusively in a dedicated Escrow Account with a scheduled commercial bank.
Commingling of customer settlement funds with the Payment Aggregator's own operational funds or using escrow balances for working capital is strictly prohibited.
PAs are prohibited from storing actual customer card credentials (Card-on-File data) on their servers; merchants and PAs must use RBI-compliant network Card-on-File Tokenisation (CoFT).

## 2. Merchant Settlement Timelines
Escrow settlement to merchants must follow strict RBI timelines depending on delivery confirmation terms:
- Standard delivery confirmation: settlement to the merchant within T+1 business day after delivery or intimation of shipment.
- Where the PA is responsible for delivery confirmation or refund guarantees: settlement within T+1 day after expiry of the refund period.
- All automated settlement reconciliations must be logged with immutable timestamps and reconciled daily against bank escrow statements.

<!-- page: 2 -->
## 3. Failed UPI Transactions — Auto-Reversal TAT & Penalty Compensation
Under RBI Harmonisation of Turn Around Time (TAT) and Customer Compensation guidelines for failed electronic transactions:
- For a failed UPI transaction where the customer's account is debited but the beneficiary account is not credited, the issuing bank must complete auto-reversal within T+1 calendar day (where T is the day of the transaction).
- If the issuing bank fails to reverse the debited amount within T+1 day, it must pay mandatory compensation of ₹100 per day of delay to the customer beyond T+1, credited automatically without requiring a customer claim.
- For failed IMPS transactions where the account is debited without beneficiary credit, auto-reversal must complete within T+1 day, with ₹100 per day delay compensation thereafter.

## 4. Cybersecurity Incident Reporting (CERT-In & RBI)
Regulated payment intermediaries and FinTech entities must report specified cybersecurity incidents (data breaches, unauthorized access to payment infrastructure, ransomware, or API credential compromise) to CERT-In within 6 hours of noticing or being brought to notice of such incidents.
Critical security logs of all ICT systems must be securely retained within Indian jurisdiction for a rolling period of 180 days.
