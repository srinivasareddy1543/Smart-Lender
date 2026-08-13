// Smart Lender Interactive UI JavaScript

document.addEventListener('DOMContentLoaded', () => {
  console.log('Smart Lender Web App initialized.');

  // Scenario Auto-fillers on Prediction Form
  const btnScenario1 = document.getElementById('btn-scenario-1');
  const btnScenario2 = document.getElementById('btn-scenario-2');

  if (btnScenario1) {
    btnScenario1.addEventListener('click', () => {
      setFormValues({
        Gender: 'Male',
        Married: 'Yes',
        Dependents: '0',
        Education: 'Graduate',
        Self_Employed: 'No',
        ApplicantIncome: 7500,
        CoapplicantIncome: 2500,
        LoanAmount: 150,
        Loan_Amount_Term: 360,
        Credit_History: '1.0',
        Property_Area: 'Urban'
      });
      showToast('Scenario 1 loaded: Low-Risk Salaried Applicant');
    });
  }

  if (btnScenario2) {
    btnScenario2.addEventListener('click', () => {
      setFormValues({
        Gender: 'Female',
        Married: 'No',
        Dependents: '1',
        Education: 'Not Graduate',
        Self_Employed: 'Yes',
        ApplicantIncome: 2800,
        CoapplicantIncome: 0,
        LoanAmount: 220,
        Loan_Amount_Term: 360,
        Credit_History: '0.0',
        Property_Area: 'Rural'
      });
      showToast('Scenario 2 loaded: High-Risk Self-Employed Applicant');
    });
  }

  function setFormValues(data) {
    for (const [key, value] of Object.entries(data)) {
      const field = document.querySelector(`[name="${key}"]`);
      if (field) {
        field.value = value;
        field.dispatchEvent(new Event('change'));
      }
    }
  }

  function showToast(msg) {
    const toast = document.createElement('div');
    toast.className = 'glass-panel';
    toast.style.position = 'fixed';
    toast.style.bottom = '20px';
    toast.style.right = '20px';
    toast.style.padding = '12px 24px';
    toast.style.color = '#818cf8';
    toast.style.fontWeight = '600';
    toast.style.zIndex = '9999';
    toast.style.boxShadow = '0 0 20px rgba(99, 102, 241, 0.4)';
    toast.textContent = msg;
    document.body.appendChild(toast);
    setTimeout(() => {
      toast.style.opacity = '0';
      toast.style.transition = 'opacity 0.4s ease';
      setTimeout(() => toast.remove(), 400);
    }, 2500);
  }

  // Smooth progress bar animations
  const progressFills = document.querySelectorAll('.progress-bar-fill');
  progressFills.forEach(fill => {
    const targetWidth = fill.getAttribute('data-width');
    if (targetWidth) {
      setTimeout(() => {
        fill.style.width = targetWidth + '%';
      }, 100);
    }
  });
});
