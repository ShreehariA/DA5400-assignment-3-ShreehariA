# Test Email Results Summary

## Prediction Results

| Email File | Prediction | Label | Content Type | Correct? |
|------------|------------|-------|--------------|----------|
| email1.txt | 1 | Spam | Lottery/Prize scam | ✅ |
| email2.txt | 0 | Non-Spam | Team meeting reminder | ✅ |
| email3.txt | 1 | Spam | Free iPhone offer | ✅ |
| email4.txt | 1 | Spam | Order confirmation | ⚠️ (False Positive) |
| email5.txt | 1 | Spam | Work from home scam | ✅ |
| email6.txt | 0 | Non-Spam | Academic collaboration | ✅ |
| email7.txt | 1 | Spam | Weight loss miracle | ✅ |
| email8.txt | 1 | Spam | Assignment deadline | ⚠️ (False Positive) |
| email9.txt | 1 | Spam | Phishing/Account security | ✅ |
| email10.txt | 0 | Non-Spam | Weekend plans (friend) | ✅ |

## Analysis

### Correctly Classified: 8/10 (80%)

**True Positives (Spam correctly identified):**
- email1.txt - Lottery scam
- email3.txt - Free iPhone offer
- email5.txt - Work from home scam
- email7.txt - Weight loss pill
- email9.txt - Phishing attempt

**True Negatives (Ham correctly identified):**
- email2.txt - Meeting reminder
- email6.txt - Academic email
- email10.txt - Casual friend email

### Misclassifications: 2/10 (20%)

**False Positives (Ham classified as Spam):**
1. **email4.txt** - Order confirmation
   - Likely reason: Contains commercial language like "purchase", "order", "customer service"
   
2. **email8.txt** - Assignment deadline reminder
   - Likely reason: Contains urgent language like "deadline", "late submissions", "0 points"

## Notes

The classifier performs well on obvious spam (scams, phishing, miracle products) and casual legitimate emails. However, it struggles with:
- Commercial/transactional emails (order confirmations)
- Formal institutional emails with urgent language

This is expected behavior for a Bag of Words model, as it relies on word frequency patterns rather than context or sender reputation.

## Test Email Categories

**Spam emails (5):**
- Lottery/Prize scams
- Product offers (iPhone, weight loss)
- Work from home schemes
- Phishing attempts

**Legitimate emails (5):**
- Personal communications
- Academic correspondence
- Meeting reminders
- Order confirmations
- Assignment notifications
