//! Pure `#![no_std]` 3D linear algebra, unit quaternions, and coordinate conversions
//! between Unity left-handed Y-up (Virt-A-Mate) and RAGE 9 right-handed Z-up (GTA VI).

use core::f32::consts::{FRAC_PI_2, PI, TAU};

#[inline]
pub fn sqrt_f32(x: f32) -> f32 {
    if !(x > 0.0) || !x.is_finite() {
        return 0.0;
    }
    let mut y = f32::from_bits((x.to_bits() >> 1) + 0x1FC0_0000);
    y = 0.5 * (y + x / y);
    y = 0.5 * (y + x / y);
    y = 0.5 * (y + x / y);
    y = 0.5 * (y + x / y);
    y
}

#[inline]
pub fn abs_f32(x: f32) -> f32 {
    if x < 0.0 { -x } else { x }
}

/// Pure `#![no_std]` `(sin(x), cos(x))` with `< 2e-6` error across all real angles.
#[inline]
pub fn sin_cos_f32(x: f32) -> (f32, f32) {
    if !x.is_finite() {
        return (0.0, 1.0);
    }
    // Range-reduce to [-PI, PI] without CRT `fmodf`.
    let q = x / TAU;
    let k = if q >= 0.0 { (q + 0.5) as i64 } else { (q - 0.5) as i64 };
    let mut r = x - (k as f32) * TAU;
    if r > PI {
        r -= TAU;
    } else if r < -PI {
        r += TAU;
    }
    // Fold into [-PI/2, PI/2] tracking cosine sign.
    let cos_sign = if r > FRAC_PI_2 {
        r = PI - r;
        -1.0
    } else if r < -FRAC_PI_2 {
        r = -PI - r;
        -1.0
    } else {
        1.0
    };
    let r2 = r * r;
    // Degree-11/10 Taylor on [-pi/2, pi/2] (< 5e-7 error even at +/-pi/2).
    let s = r
        * (1.0
            - r2 * (1.0 / 6.0
                - r2 * (1.0 / 120.0
                    - r2 * (1.0 / 5040.0
                        - r2 * (1.0 / 362_880.0 - r2 / 39_916_800.0)))));
    let c = (1.0
        - r2 * (0.5
            - r2 * (1.0 / 24.0
                - r2 * (1.0 / 720.0 - r2 * (1.0 / 40_320.0 - r2 / 3_628_800.0)))))
        * cos_sign;
    (s, c)
}

/// Pure `#![no_std]` `acos(x)` for `x in [-1.0, 1.0]` (Abramowitz & Stegun 4.4.45, `< 7e-5` rad).
#[inline]
pub fn acos_f32(x: f32) -> f32 {
    let x = x.clamp(-1.0, 1.0);
    let neg = x < 0.0;
    let ax = if neg { -x } else { x };
    let mut ret = -0.018_729_3_f32;
    ret = ret * ax + 0.074_261_0;
    ret = ret * ax - 0.212_114_4;
    ret = ret * ax + FRAC_PI_2;
    ret *= sqrt_f32((1.0 - ax).max(0.0));
    if neg { PI - ret } else { ret }
}

/// Pure `#![no_std]` `atan2(y, x)` (`< 2e-4` rad).
#[inline]
pub fn atan2_f32(y: f32, x: f32) -> f32 {
    if !x.is_finite() || !y.is_finite() || (x == 0.0 && y == 0.0) {
        return 0.0;
    }
    let ax = abs_f32(x);
    let ay = abs_f32(y);
    let a = if ax >= ay { ay / ax } else { ax / ay };
    let s = a * a;
    let mut r = ((-0.046_496_474_f32 * s + 0.159_314_22) * s - 0.327_622_76) * s * a + a;
    if ay > ax {
        r = FRAC_PI_2 - r;
    }
    if x < 0.0 {
        r = PI - r;
    }
    if y < 0.0 {
        -r
    } else {
        r
    }
}

#[inline]
pub fn v_add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub fn v_sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub fn v_scale(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[allow(dead_code)]
#[inline]
pub fn v_lerp(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

#[inline]
pub fn v_dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub fn v_cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub fn v_len_sq(a: [f32; 3]) -> f32 {
    v_dot(a, a)
}

#[inline]
pub fn v_len(a: [f32; 3]) -> f32 {
    sqrt_f32(v_len_sq(a))
}

#[inline]
pub fn v_norm(a: [f32; 3]) -> Option<[f32; 3]> {
    let l = v_len(a);
    if l > 1e-6 && l.is_finite() {
        Some(v_scale(a, 1.0 / l))
    } else {
        None
    }
}

#[inline]
pub fn v_is_finite(a: [f32; 3]) -> bool {
    a[0].is_finite() && a[1].is_finite() && a[2].is_finite()
}

/// Unit quaternion `[x, y, z, w]`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quat {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}

impl Default for Quat {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Quat {
    pub const IDENTITY: Self = Self { x: 0.0, y: 0.0, z: 0.0, w: 1.0 };

    #[inline]
    pub const fn new(x: f32, y: f32, z: f32, w: f32) -> Self {
        Self { x, y, z, w }
    }

    #[inline]
    pub const fn from_array(a: [f32; 4]) -> Self {
        Self { x: a[0], y: a[1], z: a[2], w: a[3] }
    }

    #[inline]
    pub const fn to_array(self) -> [f32; 4] {
        [self.x, self.y, self.z, self.w]
    }

    #[inline]
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite() && self.w.is_finite()
    }

    #[inline]
    pub fn dot(self, rhs: Self) -> f32 {
        self.x * rhs.x + self.y * rhs.y + self.z * rhs.z + self.w * rhs.w
    }

    #[allow(dead_code)]
    #[inline]
    pub fn norm(self) -> f32 {
        sqrt_f32(self.dot(self))
    }

    #[inline]
    pub fn normalized(self) -> Self {
        let l2 = self.dot(self);
        if !l2.is_finite() || l2 <= 1e-12 {
            return Self::IDENTITY;
        }
        let inv = 1.0 / sqrt_f32(l2);
        Self {
            x: self.x * inv,
            y: self.y * inv,
            z: self.z * inv,
            w: self.w * inv,
        }
    }

    #[inline]
    pub fn canonical(self) -> Self {
        let q = self.normalized();
        if q.w < 0.0 {
            Self { x: -q.x, y: -q.y, z: -q.z, w: -q.w }
        } else {
            q
        }
    }

    #[inline]
    pub fn conj(self) -> Self {
        Self { x: -self.x, y: -self.y, z: -self.z, w: self.w }
    }

    #[inline]
    pub fn mul(self, b: Self) -> Self {
        Self {
            x: self.w * b.x + self.x * b.w + self.y * b.z - self.z * b.y,
            y: self.w * b.y - self.x * b.z + self.y * b.w + self.z * b.x,
            z: self.w * b.z + self.x * b.y - self.y * b.x + self.z * b.w,
            w: self.w * b.w - self.x * b.x - self.y * b.y - self.z * b.z,
        }
        .normalized()
    }

    #[inline]
    pub fn rotate(self, v: [f32; 3]) -> [f32; 3] {
        let tx = 2.0 * (self.y * v[2] - self.z * v[1]);
        let ty = 2.0 * (self.z * v[0] - self.x * v[2]);
        let tz = 2.0 * (self.x * v[1] - self.y * v[0]);
        [
            v[0] + self.w * tx + (self.y * tz - self.z * ty),
            v[1] + self.w * ty + (self.z * tx - self.x * tz),
            v[2] + self.w * tz + (self.x * ty - self.y * tx),
        ]
    }

    #[inline]
    pub fn from_axis_angle(axis: [f32; 3], rad: f32) -> Self {
        let Some(u) = v_norm(axis) else {
            return Self::IDENTITY;
        };
        let (s, c) = sin_cos_f32(rad * 0.5);
        Self { x: u[0] * s, y: u[1] * s, z: u[2] * s, w: c }.normalized()
    }

    /// Rotation around RAGE `+Z` (up) by `yaw_rad` (CCW looking from above).
    #[inline]
    pub fn from_rot_z(yaw_rad: f32) -> Self {
        let (s, c) = sin_cos_f32(yaw_rad * 0.5);
        Self { x: 0.0, y: 0.0, z: s, w: c }.normalized()
    }

    /// Shortest-arc quaternion mapping unit direction `from` onto `to`.
    pub fn shortest_arc(from: [f32; 3], to: [f32; 3]) -> Self {
        let (Some(f), Some(t)) = (v_norm(from), v_norm(to)) else {
            return Self::IDENTITY;
        };
        let d = v_dot(f, t).clamp(-1.0, 1.0);
        if d > 0.999_95 {
            return Self::IDENTITY;
        }
        if d < -0.999_95 {
            let perp = if abs_f32(f[0]) < 0.8 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
            let axis = v_norm(v_cross(f, perp)).unwrap_or([0.0, 0.0, 1.0]);
            return Self { x: axis[0], y: axis[1], z: axis[2], w: 0.0 };
        }
        let c = v_cross(f, t);
        Self { x: c[0], y: c[1], z: c[2], w: 1.0 + d }.normalized()
    }

    /// Geodesic angle between two unit quaternions in radians (`[0, PI]`).
    #[allow(dead_code)]
    #[inline]
    pub fn angle_between(self, other: Self) -> f32 {
        let d = abs_f32(self.normalized().dot(other.normalized())).clamp(0.0, 1.0);
        2.0 * acos_f32(d)
    }

    /// Spherical linear interpolation along the shortest arc.
    pub fn slerp(a: Self, b: Self, t: f32) -> Self {
        let t = if t.is_finite() { t.clamp(0.0, 1.0) } else { 0.0 };
        let a = a.normalized();
        let mut b = b.normalized();
        let mut d = a.dot(b);
        if d < 0.0 {
            d = -d;
            b = Self { x: -b.x, y: -b.y, z: -b.z, w: -b.w };
        }
        if d > 0.9995 {
            return Self {
                x: a.x + (b.x - a.x) * t,
                y: a.y + (b.y - a.y) * t,
                z: a.z + (b.z - a.z) * t,
                w: a.w + (b.w - a.w) * t,
            }
            .normalized();
        }
        let theta = acos_f32(d.clamp(-1.0, 1.0));
        let (sin_theta, _) = sin_cos_f32(theta);
        if sin_theta <= 1e-6 {
            return a;
        }
        let (s0, _) = sin_cos_f32((1.0 - t) * theta);
        let (s1, _) = sin_cos_f32(t * theta);
        let w0 = s0 / sin_theta;
        let w1 = s1 / sin_theta;
        Self {
            x: a.x * w0 + b.x * w1,
            y: a.y * w0 + b.y * w1,
            z: a.z * w0 + b.z * w1,
            w: a.w * w0 + b.w * w1,
        }
        .normalized()
    }

    /// Clamps a delta quaternion to at most `max_rad` from identity.
    pub fn clamp_angle(self, max_rad: f32) -> Self {
        let q = self.canonical();
        let angle = 2.0 * acos_f32(q.w.clamp(-1.0, 1.0));
        if angle <= max_rad || angle <= 1e-6 {
            return q;
        }
        Self::slerp(Self::IDENTITY, q, max_rad / angle)
    }

    /// Decomposes `self` into `swing * twist` around unit `axis` (`self = swing * twist`).
    #[allow(dead_code)]
    pub fn swing_twist(self, axis: [f32; 3]) -> (Self, Self) {
        let q = self.normalized();
        let Some(u) = v_norm(axis) else {
            return (q, Self::IDENTITY);
        };
        let p = v_dot([q.x, q.y, q.z], u);
        let twist = Self { x: u[0] * p, y: u[1] * p, z: u[2] * p, w: q.w }.normalized();
        let swing = q.mul(twist.conj());
        (swing, twist)
    }

    /// Exact rotation quaternion mapping right-handed orthonormal basis `src = [x0, y0, z0]`
    /// onto right-handed orthonormal basis `dst = [x1, y1, z1]` (`R = dst * src^T`, Shepperd's method).
    pub fn from_basis_to_basis(src: [[f32; 3]; 3], dst: [[f32; 3]; 3]) -> Self {
        // Entry r[row][col] = sum_k dst[k][row] * src[k][col]
        let mut r = [[0.0f32; 3]; 3];
        for row in 0..3 {
            for col in 0..3 {
                r[row][col] = dst[0][row] * src[0][col]
                    + dst[1][row] * src[1][col]
                    + dst[2][row] * src[2][col];
            }
        }
        let tr = r[0][0] + r[1][1] + r[2][2];
        let q = if tr > 0.0 {
            let s = sqrt_f32(tr + 1.0) * 2.0;
            Self {
                x: (r[2][1] - r[1][2]) / s,
                y: (r[0][2] - r[2][0]) / s,
                z: (r[1][0] - r[0][1]) / s,
                w: 0.25 * s,
            }
        } else if r[0][0] > r[1][1] && r[0][0] > r[2][2] {
            let s = sqrt_f32((1.0 + r[0][0] - r[1][1] - r[2][2]).max(1e-12)) * 2.0;
            Self {
                x: 0.25 * s,
                y: (r[0][1] + r[1][0]) / s,
                z: (r[0][2] + r[2][0]) / s,
                w: (r[2][1] - r[1][2]) / s,
            }
        } else if r[1][1] > r[2][2] {
            let s = sqrt_f32((1.0 + r[1][1] - r[0][0] - r[2][2]).max(1e-12)) * 2.0;
            Self {
                x: (r[0][1] + r[1][0]) / s,
                y: 0.25 * s,
                z: (r[1][2] + r[2][1]) / s,
                w: (r[0][2] - r[2][0]) / s,
            }
        } else {
            let s = sqrt_f32((1.0 + r[2][2] - r[0][0] - r[1][1]).max(1e-12)) * 2.0;
            Self {
                x: (r[0][2] + r[2][0]) / s,
                y: (r[1][2] + r[2][1]) / s,
                z: 0.25 * s,
                w: (r[1][0] - r[0][1]) / s,
            }
        };
        q.canonical()
    }

    /// Packs a unit quaternion into `i16` (`q * 32767.0`, canonical `w >= 0`).
    #[inline]
    pub fn pack_i16(self) -> [i16; 4] {
        let q = self.canonical();
        let enc = |v: f32| -> i16 {
            let scaled = (v * 32767.0).clamp(-32767.0, 32767.0);
            if scaled >= 0.0 { (scaled + 0.5) as i16 } else { (scaled - 0.5) as i16 }
        };
        [enc(q.x), enc(q.y), enc(q.z), enc(q.w)]
    }

    /// Unpacks a unit quaternion from `i16`.
    #[inline]
    pub fn unpack_i16(q: [i16; 4]) -> Self {
        const INV: f32 = 1.0 / 32767.0;
        Self {
            x: q[0] as f32 * INV,
            y: q[1] as f32 * INV,
            z: q[2] as f32 * INV,
            w: q[3] as f32 * INV,
        }
        .normalized()
    }
}

/// Converts Unity left-handed Euler degrees `(rx, ry, rz)` (`Quaternion.Euler(x, y, z)`,
/// intrinsic `Z-X-Y` -> `Q_y * Q_x * Q_z`) into a Unity unit quaternion `[x, y, z, w]`.
pub fn unity_euler_deg_to_quat(rx_deg: f32, ry_deg: f32, rz_deg: f32) -> Quat {
    const HALF_DEG2RAD: f32 = PI / 360.0;
    let (sx, cx) = sin_cos_f32(rx_deg * HALF_DEG2RAD);
    let (sy, cy) = sin_cos_f32(ry_deg * HALF_DEG2RAD);
    let (sz, cz) = sin_cos_f32(rz_deg * HALF_DEG2RAD);
    let qy = Quat::new(0.0, sy, 0.0, cy);
    let qx = Quat::new(sx, 0.0, 0.0, cx);
    let qz = Quat::new(0.0, 0.0, sz, cz);
    qy.mul(qx).mul(qz).normalized()
}

/// Converts a position from Unity left-handed Y-up (`+X` Right, `+Y` Up, `+Z` Forward)
/// into RAGE 9 right-handed Z-up (`+X` Right, `+Y` Forward, `+Z` Up).
#[inline]
pub fn unity_pos_to_rage(p: [f32; 3]) -> [f32; 3] {
    [p[0], p[2], p[1]]
}

/// Converts a unit quaternion from Unity left-handed Y-up (`+X` Right, `+Y` Up, `+Z` Forward)
/// into RAGE 9 right-handed Z-up (`+X` Right, `+Y` Forward, `+Z` Up).
///
/// Under the handedness-flipping axis swap `(x, y, z)_U -> (x, z, y)_R` (`det = -1`),
/// the corresponding proper rotation quaternion is `(-qx, -qz, -qy, qw)`:
/// - Unity `+90 deg` around `+Y_U` (turns `+Z_U` fwd -> `+X_U` right) maps to
///   RAGE `-90 deg` around `+Z_R` (turns `+Y_R` fwd -> `+X_R` right).
/// - Unity `+90 deg` around `+X_U` (turns `+Y_U` up -> `+Z_U` fwd) maps to
///   RAGE `-90 deg` around `+X_R` (turns `+Z_R` up -> `+Y_R` fwd).
#[inline]
pub fn unity_quat_to_rage(q: [f32; 4]) -> Quat {
    Quat::new(-q[0], -q[2], -q[1], q[3]).normalized()
}

/// Smoothstep `3u^2 - 2u^3` on `[0, 1]`.
#[inline]
pub fn smoothstep01(u: f32) -> f32 {
    let u = if u.is_finite() { u.clamp(0.0, 1.0) } else { 0.0 };
    u * u * (3.0 - 2.0 * u)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unity_to_rage_rotation_axes_exact() {
        // Unity +90 deg around +Y (clockwise from above: +Z fwd -> +X right).
        let s45 = sqrt_f32(0.5);
        let q_u_yaw = [0.0, s45, 0.0, s45];
        let q_r_yaw = unity_quat_to_rage(q_u_yaw);
        let fwd_turned = q_r_yaw.rotate([0.0, 1.0, 0.0]);
        assert!((fwd_turned[0] - 1.0).abs() < 1e-4, "expected +X right, got {fwd_turned:?}");
        assert!(fwd_turned[1].abs() < 1e-4);
        assert!(fwd_turned[2].abs() < 1e-4);

        // Unity +90 deg around +X (pitch nose down: +Y up -> +Z fwd).
        let q_u_pitch = [s45, 0.0, 0.0, s45];
        let q_r_pitch = unity_quat_to_rage(q_u_pitch);
        let up_pitched = q_r_pitch.rotate([0.0, 0.0, 1.0]);
        assert!(up_pitched[0].abs() < 1e-4);
        assert!((up_pitched[1] - 1.0).abs() < 1e-4, "expected +Y fwd, got {up_pitched:?}");
        assert!(up_pitched[2].abs() < 1e-4);
    }

    #[test]
    fn quat_pack_unpack_roundtrip() {
        let q = Quat::from_axis_angle([0.3, -0.7, 0.6], 1.42);
        let unpacked = Quat::unpack_i16(q.pack_i16());
        assert!(q.angle_between(unpacked) < 1e-3);
    }

    #[test]
    fn basis_to_basis_rotation_exact() {
        let q_ref = Quat::from_axis_angle([0.4, -0.6, 0.7], 1.15);
        let src = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let dst = [q_ref.rotate(src[0]), q_ref.rotate(src[1]), q_ref.rotate(src[2])];
        let q_got = Quat::from_basis_to_basis(src, dst);
        assert!(q_got.angle_between(q_ref) < 1e-4, "basis rotation mismatch");
    }

    #[test]
    fn unity_euler_deg_to_quat_matches_unity_zxy() {
        let q180 = unity_euler_deg_to_quat(0.0, 180.0, 0.0);
        assert!(abs_f32(abs_f32(q180.y) - 1.0) < 1e-4);
        assert!(abs_f32(q180.w) < 1e-4);
        let q90r = unity_quat_to_rage(unity_euler_deg_to_quat(0.0, 90.0, 0.0).to_array());
        let fwd = q90r.rotate([0.0, 1.0, 0.0]);
        assert!(abs_f32(fwd[0] - 1.0) < 1e-4 && abs_f32(fwd[1]) < 1e-4);
    }

    #[test]
    fn trig_accuracy() {
        for deg in (-360..=360).step_by(15) {
            let rad = (deg as f32) * PI / 180.0;
            let (s, c) = sin_cos_f32(rad);
            assert!((s - rad.sin()).abs() < 2e-5, "sin({deg})");
            assert!((c - rad.cos()).abs() < 2e-5, "cos({deg})");
        }
        for i in -20..=20 {
            let x = i as f32 / 20.0;
            assert!((acos_f32(x) - x.acos()).abs() < 2e-4, "acos({x})");
        }
    }
}
