//! Optimizer configuration and strict CFL-stability validation for `StreamBlockNCA-Zero(k2)`.

use std::fmt;

/// Default base seed for stateless Philox-4x32-10 stochastic rounding.
pub const DEFAULT_SEED: u64 = 0x5342_4E30_2026_0001;

/// Validation error returned when building or mutating a [`Config`] or registering invalid shapes.
#[derive(Clone, Debug, PartialEq)]
pub enum ConfigError {
    /// Strict CFL diffusion stability condition violated: `alpha_sp + alpha_dep > 0.5`.
    CflViolation { alpha_sp: f32, alpha_dep: f32 },
    /// A configuration field or registration argument failed validation.
    InvalidParam {
        field: &'static str,
        reason: &'static str,
    },
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ConfigError::CflViolation {
                alpha_sp,
                alpha_dep,
            } => write!(
                f,
                "CFL stability violation: alpha_sp ({alpha_sp}) + alpha_dep ({alpha_dep}) = {} > 0.5",
                alpha_sp + alpha_dep
            ),
            ConfigError::InvalidParam { field, reason } => {
                write!(f, "invalid parameter `{field}`: {reason}")
            }
        }
    }
}

impl std::error::Error for ConfigError {}

/// Validated hyperparameter configuration for `StreamBlockNCA-Zero(k2)`.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub lr: f32,
    pub weight_decay: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub adam_eps: f32,
    pub per_param_rms_clip: f32,
    pub rms_clip: f32,
    pub loss_scale: f32,
    pub nca_every: u32,
    pub beta_u: f32,
    pub beta_rho: f32,
    pub beta_e: f32,
    pub alpha_sp: f32,
    pub alpha_dep: f32,
    pub nca_decay: f32,
    pub w_rho: f32,
    pub w_u: f32,
    pub w_depth: f32,
    pub hier_var_weight: f32,
    pub delta_max: f32,
    pub gain_log_clamp: f32,
    pub seed: u64,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            lr: 3.5e-5,
            weight_decay: 0.01,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-16,
            adam_eps: 1e-8,
            per_param_rms_clip: 0.003,
            rms_clip: 1.0,
            loss_scale: 1.0,
            nca_every: 2,
            beta_u: 0.9,
            beta_rho: 0.85,
            beta_e: 0.9,
            alpha_sp: 0.20,
            alpha_dep: 0.15,
            nca_decay: 0.08,
            w_rho: 0.45,
            w_u: 0.15,
            w_depth: 0.25,
            hier_var_weight: 0.50,
            delta_max: 0.50,
            gain_log_clamp: 1.5,
            seed: DEFAULT_SEED,
        }
    }
}

impl Config {
    /// Start constructing a validated [`Config`] with defaults from SPEC.md §3.
    #[inline]
    pub fn builder() -> ConfigBuilder {
        ConfigBuilder {
            inner: Config::default(),
        }
    }

    /// Strictly validate every hyperparameter and the CFL diffusion invariant.
    pub fn validate(&self) -> Result<(), ConfigError> {
        check_finite_ge_zero("lr", self.lr)?;
        check_finite_ge_zero("weight_decay", self.weight_decay)?;
        check_unit_half_open("beta1", self.beta1)?;
        check_unit_half_open("beta2", self.beta2)?;
        check_finite_gt_zero("eps", self.eps)?;
        check_finite_gt_zero("adam_eps", self.adam_eps)?;
        check_finite_ge_zero("per_param_rms_clip", self.per_param_rms_clip)?;
        check_finite_gt_zero("rms_clip", self.rms_clip)?;
        check_finite_gt_zero("loss_scale", self.loss_scale)?;
        if self.nca_every < 1 {
            return Err(ConfigError::InvalidParam {
                field: "nca_every",
                reason: "must be >= 1",
            });
        }
        check_unit_half_open("beta_u", self.beta_u)?;
        check_unit_half_open("beta_rho", self.beta_rho)?;
        check_unit_half_open("beta_e", self.beta_e)?;
        check_finite_ge_zero("alpha_sp", self.alpha_sp)?;
        check_finite_ge_zero("alpha_dep", self.alpha_dep)?;
        if self.alpha_sp + self.alpha_dep > 0.5 {
            return Err(ConfigError::CflViolation {
                alpha_sp: self.alpha_sp,
                alpha_dep: self.alpha_dep,
            });
        }
        check_unit_half_open("nca_decay", self.nca_decay)?;
        check_finite("w_rho", self.w_rho)?;
        check_finite("w_u", self.w_u)?;
        check_finite("w_depth", self.w_depth)?;
        check_finite("hier_var_weight", self.hier_var_weight)?;
        check_finite_gt_zero("delta_max", self.delta_max)?;
        check_finite_gt_zero("gain_log_clamp", self.gain_log_clamp)?;
        Ok(())
    }
}

/// Fluent builder for [`Config`].
#[derive(Clone, Debug)]
pub struct ConfigBuilder {
    inner: Config,
}

impl Default for ConfigBuilder {
    fn default() -> Self {
        Config::builder()
    }
}

impl ConfigBuilder {
    pub fn lr(mut self, v: f32) -> Self {
        self.inner.lr = v;
        self
    }

    pub fn weight_decay(mut self, v: f32) -> Self {
        self.inner.weight_decay = v;
        self
    }

    pub fn beta1(mut self, v: f32) -> Self {
        self.inner.beta1 = v;
        self
    }

    pub fn beta2(mut self, v: f32) -> Self {
        self.inner.beta2 = v;
        self
    }

    pub fn eps(mut self, v: f32) -> Self {
        self.inner.eps = v;
        self
    }

    pub fn adam_eps(mut self, v: f32) -> Self {
        self.inner.adam_eps = v;
        self
    }

    pub fn per_param_rms_clip(mut self, v: f32) -> Self {
        self.inner.per_param_rms_clip = v;
        self
    }

    pub fn rms_clip(mut self, v: f32) -> Self {
        self.inner.rms_clip = v;
        self
    }

    pub fn loss_scale(mut self, v: f32) -> Self {
        self.inner.loss_scale = v;
        self
    }

    pub fn nca_every(mut self, v: u32) -> Self {
        self.inner.nca_every = v;
        self
    }

    pub fn beta_u(mut self, v: f32) -> Self {
        self.inner.beta_u = v;
        self
    }

    pub fn beta_rho(mut self, v: f32) -> Self {
        self.inner.beta_rho = v;
        self
    }

    pub fn beta_e(mut self, v: f32) -> Self {
        self.inner.beta_e = v;
        self
    }

    pub fn alpha_sp(mut self, v: f32) -> Self {
        self.inner.alpha_sp = v;
        self
    }

    pub fn alpha_dep(mut self, v: f32) -> Self {
        self.inner.alpha_dep = v;
        self
    }

    pub fn nca_decay(mut self, v: f32) -> Self {
        self.inner.nca_decay = v;
        self
    }

    pub fn w_rho(mut self, v: f32) -> Self {
        self.inner.w_rho = v;
        self
    }

    pub fn w_u(mut self, v: f32) -> Self {
        self.inner.w_u = v;
        self
    }

    pub fn w_depth(mut self, v: f32) -> Self {
        self.inner.w_depth = v;
        self
    }

    pub fn hier_var_weight(mut self, v: f32) -> Self {
        self.inner.hier_var_weight = v;
        self
    }

    pub fn delta_max(mut self, v: f32) -> Self {
        self.inner.delta_max = v;
        self
    }

    pub fn gain_log_clamp(mut self, v: f32) -> Self {
        self.inner.gain_log_clamp = v;
        self
    }

    pub fn seed(mut self, v: u64) -> Self {
        self.inner.seed = v;
        self
    }

    /// Validate all fields (including strict CFL `alpha_sp + alpha_dep <= 0.5`) and return [`Config`].
    pub fn build(self) -> Result<Config, ConfigError> {
        self.inner.validate()?;
        Ok(self.inner)
    }
}

#[inline]
fn check_finite(field: &'static str, v: f32) -> Result<(), ConfigError> {
    if !v.is_finite() {
        return Err(ConfigError::InvalidParam {
            field,
            reason: "must be finite",
        });
    }
    Ok(())
}

#[inline]
fn check_finite_ge_zero(field: &'static str, v: f32) -> Result<(), ConfigError> {
    if !v.is_finite() || v < 0.0 {
        return Err(ConfigError::InvalidParam {
            field,
            reason: "must be finite and >= 0.0",
        });
    }
    Ok(())
}

#[inline]
fn check_finite_gt_zero(field: &'static str, v: f32) -> Result<(), ConfigError> {
    if !v.is_finite() || v <= 0.0 {
        return Err(ConfigError::InvalidParam {
            field,
            reason: "must be finite and > 0.0",
        });
    }
    Ok(())
}

#[inline]
fn check_unit_half_open(field: &'static str, v: f32) -> Result<(), ConfigError> {
    if !v.is_finite() || !(0.0..1.0).contains(&v) {
        return Err(ConfigError::InvalidParam {
            field,
            reason: "must be finite and in [0.0, 1.0)",
        });
    }
    Ok(())
}
