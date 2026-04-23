import pandas as pd
import os

print("Generating expanded synthetic legal dataset...")
os.makedirs("data", exist_ok=True)

# An expanded dataset to ensure the ML model trains well and generates beautiful graphs
data = {
    'clause_text': [
        # --- STANDARD / SAFE CLAUSES (Label 0) ---
        "The tenant agrees to pay rent on the first day of each month.",
        "This agreement shall be governed by the laws of the State of California.",
        "Either party may terminate this contract with 30 days written notice.",
        "The contractor will provide weekly progress reports to the project manager.",
        "Confidential information shall remain the property of the disclosing party.",
        "Payment is due within 15 days of invoice receipt.",
        "The company agrees to provide the services outlined in Appendix A.",
        "Both parties agree to act in good faith to resolve any disputes.",
        "This contract represents the entire agreement between the parties.",
        "Any amendments to this agreement must be made in writing and signed by both parties.",
        "The consultant will be paid at an hourly rate of $150.",
        "If any provision of this agreement is found to be invalid, the remaining provisions will continue in full force.",
        "The software is provided on an 'as-is' basis, subject to the warranty terms below.",
        "Notices must be sent via certified mail to the addresses listed on page one.",
        "The employee is entitled to 20 days of paid time off per calendar year.",
        "Delivery of the final product shall occur no later than December 31st.",
        "The landlord will maintain the structural integrity of the building.",
        "This non-disclosure agreement is valid for a period of two years from the date of signing.",
        "The independent contractor is responsible for paying their own state and federal taxes.",
        "Neither party shall be held liable for delays caused by acts of God or natural disasters.",
        
        # --- RED FLAG / RISKY CLAUSES (Label 1) ---
        "The company reserves the right to terminate this contract at its sole discretion.",
        "Contractor agrees to waive all rights to sue for damages in perpetuity.",
        "Customer shall pay a $5000 penalty if the payment is delayed by more than two days.",
        "User agrees to mandatory binding arbitration and waives the right to a class action lawsuit.",
        "The provider may change these terms at any time without notice.",
        "Employee assumes all liability for any injuries sustained on company property regardless of fault.",
        "This subscription will auto-renew indefinitely unless canceled 120 days in advance.",
        "The creator surrenders all intellectual property rights to the company in perpetuity without compensation.",
        "We reserve the right to share your personal data with third-party marketing affiliates.",
        "The tenant will pay a daily penalty of $100 for any minor violation of the building code.",
        "The employer may alter the employee's compensation structure at its sole discretion.",
        "By using this software, you waive all rights to claim any damages for data loss.",
        "The company limits its liability to a maximum of $1.00 for any breach of contract.",
        "This agreement grants the publisher an exclusive license in perpetuity across the universe.",
        "The customer agrees that all subscription fees are strictly non-refundable under any circumstances.",
        "We may suspend your account immediately without notice for any reason we deem fit.",
        "Any disputes must be resolved via arbitration in a jurisdiction chosen solely by the vendor.",
        "The user agrees to indemnify and hold the company harmless from all liability whatsoever.",
        "Failure to opt-out within 24 hours constitutes agreement to an auto-renew cycle.",
        "The buyer accepts the property with all faults and waives all rights to future inspections."
    ],
    'label': [
        # 20 Safe Clauses (0)
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        # 20 Risky Clauses (1)
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1
    ]
}

df = pd.DataFrame(data)
df.to_csv("data/legal_dataset.csv", index=False)
print(f"✅ Success: 'data/legal_dataset.csv' created with {len(df)} clauses!")