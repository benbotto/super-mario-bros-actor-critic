from config.constants import ASSETS_DIR
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

r = np.linspace(0.4, 1.6, 400)
eps = 0.2

loss_pos = -np.minimum(r * 1.0, np.clip(r, 1 - eps, 1 + eps) * 1.0)
loss_neg = -np.minimum(r * -1.0, np.clip(r, 1 - eps, 1 + eps) * -1.0)

plt.figure(figsize=(8, 5), facecolor='white')
plt.plot(r, loss_pos, label='Positive Advantage (A = +1)', linewidth=2)
plt.plot(r, loss_neg, label='Negative Advantage (A = -1)', linewidth=2)

plt.axvline(1 - eps, color='gray', linestyle='--', alpha=0.6)
plt.axvline(1.0, color='black', linestyle=':', alpha=0.6)
plt.axvline(1 + eps, color='gray', linestyle='--', alpha=0.6)

plt.scatter([1.2, 0.8], [-1.2, 0.8], color='red', zorder=5)
plt.title('PPO Clipped Policy Loss vs. Probability Ratio (epsilon = 0.2)')
plt.xlabel('Probability Ratio r = pi(a|s) / pi_old(a|s)')
plt.ylabel('Policy Loss L_CLIP(r)')
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(f'{ASSETS_DIR}/ppo_policy_loss.svg', format='svg')
