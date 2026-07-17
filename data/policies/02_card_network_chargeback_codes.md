# Card Network Chargeback Reason Codes (Internal Reference)
*Internal policy reference — Cedar Valley Community Bank*

This internal mapping simplifies common card network reason codes into categories our
agents and tools use when classifying a dispute.

## Category: FRAUD_UNAUTHORIZED
The cardholder states they did not authorize or participate in the transaction. Typical
network codes: "10.4 Other Fraud – Card Absent Environment", "UA01 Fraud – Card Not
Present". Requires fraud affidavit or verbal attestation, and a device/location risk check.

## Category: GOODS_NOT_RECEIVED
Cardholder paid for goods or services that were never delivered. Typical network codes:
"13.1 Merchandise/Services Not Received". Requires expected delivery date and proof the
cardholder attempted to resolve with the merchant first.

## Category: NOT_AS_DESCRIBED
Goods or services received but materially different from what was advertised or agreed.
Typical network codes: "13.3 Not as Described or Defective Merchandise". Requires details
of the defect/discrepancy and any merchant communication.

## Category: DUPLICATE_PROCESSING
The same purchase was billed more than once. Typical network codes: "12.6.1 Duplicate
Processing". Requires the two (or more) transaction IDs believed to be duplicates.

## Category: CREDIT_NOT_PROCESSED
Merchant agreed to refund but the credit never posted. Typical network codes: "13.6 Credit
Not Processed". Requires proof of the merchant's refund confirmation (email, receipt, etc.).

## Category: SUBSCRIPTION_CANCELLED
Recurring billing continued after the cardholder cancelled. Requires cancellation
confirmation date/reference if available.

## Category: ATM_CASH_DISPUTE
ATM withdrawal where cash was not fully dispensed but the account was debited. Handled
under Regulation E EFT error rules rather than card network chargeback rules.
