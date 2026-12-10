
functions {
  // =========================================================
  // 1. Binary search for the index
  // =========================================================
  int get_index(real val, int N_grid, data vector grid) {
    int left = 1;
    int right = N_grid;
    int mid;

    if (val <= grid[1])
      return 1;

    if (val >= grid[N_grid])
      return N_grid - 1;

    while (left < right - 1) {
      mid = left + (right - left) %/% 2;

      if (val < grid[mid])
        right = mid;
      else
        left = mid;
    }

    return left;
  }

  // =========================================================
  // 2. Bicubic Hermite evaluation
  // =========================================================
  real evaluate_hermite(data vector C, real t, real u) {
    real P0 = C[1]  + u * (C[2]  + u * (C[3]  + u * C[4]));
    real P1 = C[5]  + u * (C[6]  + u * (C[7]  + u * C[8]));
    real P2 = C[9]  + u * (C[10] + u * (C[11] + u * C[12]));
    real P3 = C[13] + u * (C[14] + u * (C[15] + u * C[16]));

    return P0 + t * (P1 + t * (P2 + t * P3));
  }

  // =========================================================
  // 3. Partial log-likelihood
  // =========================================================
  real partial_sum(
    array[,] int counts_slice,
    int start,
    int end,
    int P,

    data array[,] real time_med,
    data array[,] real relative_eff,

    int N_fsd,
    data array[,,,,] vector coefs_table,

    int j_m2,
    real u,
    int k_a,
    real w_a,
    array[] int i_E0_arr,
    array[] real t_arr,

    vector P_f,
    real A,
    vector B_bg
  ) {
    real lp = 0.0;

    for (i in 1:(end - start + 1)) {
      int idx = start + i - 1;

      for (p in 1:P) {
        real I_total = 0.0;

        for (k in 1:N_fsd) {
          int i_E0 = i_E0_arr[k];
          real t = t_arr[k];

          real I_1 = evaluate_hermite(
            coefs_table[idx, p, k_a, i_E0, j_m2],
            t, u
          );

          real I_2 = evaluate_hermite(
            coefs_table[idx, p, k_a + 1, i_E0, j_m2],
            t, u
          );

          // Linear interpolation between alpha layers.
          real I_k = (1.0 - w_a) * I_1 + w_a * I_2;

          // Enforce positivity before summing over the FSD.
          I_total += P_f[k] * fmax(I_k, 0.0);
        }

        {
          real signal_rate = A * I_total;
          real mu = time_med[idx, p]
                    * relative_eff[idx, p]
                    * (signal_rate + B_bg[p]);

          lp += poisson_lpmf(counts_slice[i, p] | mu + 1e-12);
        }
      }
    }

    return lp;
  }
}

data {
  int<lower=1> N;
  int<lower=1> P;

  array[N, P] real qU_eff;
  array[N, P] int<lower=0> counts;
  array[N, P] real<lower=0> time_med;
  array[N, P] real<lower=0> relative_eff;

  // Grids.
  int<lower=2> NE0;
  int<lower=2> Nm2;
  int<lower=2> N_alpha;

  vector[NE0] E0_grid;
  vector[Nm2] m2_grid;
  vector[N_alpha] alpha_grid;

  // Bicubic coefficients.
  array[N, P, N_alpha, NE0 - 1, Nm2 - 1] vector[16] coefs_table;

  // FSD.
  int<lower=1> N_fsd;
  vector[N_fsd] V_f;
  vector<lower=0>[N_fsd] alpha_fsd;
}

transformed data {
  // Keep the values from your original model.
  real sigma_doppler = 0.094;
  real lambda_nominal = 2.053e-2;

  real fuerza_prior = 2500.0;
  vector[4] pesos_teoricos = [0.70, 0.13, 0.12, 0.05]';
  vector[4] alpha_pesos = fuerza_prior * pesos_teoricos;

  // Check the domain of the squared mass.
  if (m2_grid[1] > -1.0 || m2_grid[Nm2] < 1.0)
    reject("m2_grid debe cubrir el intervalo [-1, 1] eV^2.");

  for (i in 2:NE0) {
    if (E0_grid[i] <= E0_grid[i - 1])
      reject("E0_grid debe ser estrictamente creciente.");
  }

  for (i in 2:Nm2) {
    if (m2_grid[i] <= m2_grid[i - 1])
      reject("m2_grid debe ser estrictamente creciente.");
  }

  for (i in 2:N_alpha) {
    if (alpha_grid[i] <= alpha_grid[i - 1])
      reject("alpha_grid debe ser estrictamente creciente.");
  }
}

parameters {
  // Parameter inferred directly: neutrino mass [eV].
  real<lower=0,upper=1> m_nu;

  real E0_offset;

  real<lower=alpha_grid[1], upper=alpha_grid[N_alpha]> alpha;

  real<lower=0> A_raw;
  vector<lower=0>[P] B_bg;

  real<lower=10.0, upper=30.0> mu_c2;
  real<lower=24.0, upper=48.0> mu_c3;
  real<lower=65.0, upper=71.0> mu_c4;

  simplex[4] pesos_campanas;
  vector<lower=0>[4] sigma_intrinseco;
}

transformed parameters {
  real m2_nu = square(m_nu);
  real E0 = 18574.0 + E0_offset;
  real A = A_raw * 1e-14;

  vector[4] mu_campanas;
  vector[N_fsd] P_f = rep_vector(0.0, N_fsd);

  mu_campanas[1] = 1.7;
  mu_campanas[2] = mu_c2;
  mu_campanas[3] = mu_c3;
  mu_campanas[4] = mu_c4;

  // FSD: mixture of Gaussians normalized on the grid.
  for (c in 1:4) {
    vector[N_fsd] campana;
    real sigma_eff = sqrt(
      square(sigma_intrinseco[c]) + square(sigma_doppler)
    );

    for (k in 1:N_fsd) {
      campana[k] = exp(
        -0.5 * square((V_f[k] - mu_campanas[c]) / sigma_eff)
      );
    }

    P_f += pesos_campanas[c] * (campana / sum(campana));
  }

  P_f = P_f / sum(P_f);
}

model {
  // Squared-mass coordinate.
  int j_m2 = get_index(m2_nu, Nm2, m2_grid);
  real m2_left = m2_grid[j_m2];
  real m2_right = m2_grid[j_m2 + 1];

  real u = fmin(
    fmax((m2_nu - m2_left) / (m2_right - m2_left), 0.0),
    1.0
  );

  // Scattering coordinate.
  int k_a = get_index(alpha, N_alpha, alpha_grid);
  real a_left = alpha_grid[k_a];
  real a_right = alpha_grid[k_a + 1];

  real w_a = fmin(
    fmax((alpha - a_left) / (a_right - a_left), 0.0),
    1.0
  );

  array[N_fsd] int i_E0_arr;
  array[N_fsd] real t_arr;

  // Effective endpoints for each final state.
  for (k in 1:N_fsd) {
    real E0_eff = E0 - V_f[k];
    int i_E0 = get_index(E0_eff, NE0, E0_grid);
    real E0_left = E0_grid[i_E0];
    real E0_right = E0_grid[i_E0 + 1];

    i_E0_arr[k] = i_E0;

    t_arr[k] = fmin(
      fmax((E0_eff - E0_left) / (E0_right - E0_left), 0.0),
      1.0
    );
  }

  // Priors.
  m_nu ~ uniform(0, 1);

  E0_offset ~ normal(0, 2);
  A_raw ~ normal(0.315, 1);
  B_bg ~ normal(0.009, 0.01);
  alpha ~ normal(0, 1);

  pesos_campanas ~ dirichlet(alpha_pesos);

  sigma_intrinseco[1] ~ normal(0.45, 0.05);
  sigma_intrinseco[2] ~ normal(1.73, 0.15);
  sigma_intrinseco[3] ~ normal(2.30, 0.20);
  sigma_intrinseco[4] ~ normal(4.50, 0.40);

  mu_c2 ~ normal(28.0, 1.0 / 3.0);
  mu_c3 ~ normal(36.0, 1.0 / 3.0);
  mu_c4 ~ normal(68.0, 1.0 / 3.0);

  target += reduce_sum(
    partial_sum, counts, 1, P,
    time_med, relative_eff,
    N_fsd, coefs_table,
    j_m2, u, k_a, w_a,
    i_E0_arr, t_arr,
    P_f, A, B_bg
  );
}
