//! `StablePseudonymRegistry`: HMAC-SHA256 patient/UID pseudonyms and date shifts.

use std::collections::{BTreeMap, HashMap};

use hmac::{Hmac, KeyInit, Mac};
use sha2::Sha256;

use crate::error::DicomError;
use crate::pyunicode::py_strip;

type HmacSha256 = Hmac<Sha256>;

/// Minimum secret length in bytes.
pub const MIN_SECRET_BYTES: usize = 32;

/// Which mapping a pseudonym belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MappingKind {
    Patient,
    Uid,
}

impl MappingKind {
    const fn label(self) -> &'static str {
        match self {
            Self::Patient => "patient",
            Self::Uid => "UID",
        }
    }
}

/// One-to-one mapping with a reverse index for collision checks.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct Mapping {
    forward: BTreeMap<String, String>,
    reverse: HashMap<String, String>,
}

impl Mapping {
    fn from_pairs(pairs: Vec<(String, String)>, label: &'static str) -> Result<Self, DicomError> {
        let mut forward = BTreeMap::new();
        for (old, new) in pairs {
            // Python built a dict: later duplicates of a key win.
            forward.insert(old, new);
        }
        validate_one_to_one(&forward, label)?;
        let reverse = forward
            .iter()
            .map(|(old, new)| (new.clone(), old.clone()))
            .collect();
        Ok(Self { forward, reverse })
    }

    fn insert_unique(
        &mut self,
        original: &str,
        pseudonym: String,
        label: &'static str,
    ) -> Result<(), DicomError> {
        if let Some(conflicting) = self.reverse.get(&pseudonym)
            && conflicting != original
        {
            return Err(DicomError::PseudonymCollision {
                label,
                original: original.to_owned(),
                conflicting: conflicting.clone(),
            });
        }
        self.reverse.insert(pseudonym.clone(), original.to_owned());
        self.forward.insert(original.to_owned(), pseudonym);
        Ok(())
    }
}

/// `_validate_one_to_one`.
///
/// # Errors
/// Empty (after Python `strip`) originals or pseudonyms, or duplicate pseudonyms.
pub fn validate_one_to_one(
    mappings: &BTreeMap<String, String>,
    label: &'static str,
) -> Result<(), DicomError> {
    if mappings
        .iter()
        .any(|(old, new)| py_strip(old).is_empty() || py_strip(new).is_empty())
    {
        return Err(DicomError::EmptyMappingValue { label });
    }
    let mut seen = std::collections::HashSet::with_capacity(mappings.len());
    if mappings.values().any(|new| !seen.insert(new)) {
        return Err(DicomError::NotOneToOne { label });
    }
    Ok(())
}

/// Deterministic patient/UID/date mappings with optional persisted seeds.
#[derive(Debug, Clone)]
pub struct PseudonymRegistry {
    secret: Vec<u8>,
    patients: Mapping,
    uids: Mapping,
}

impl PseudonymRegistry {
    /// Creates a registry from a secret and previously persisted mappings.
    ///
    /// # Errors
    /// A secret below [`MIN_SECRET_BYTES`] or invalid mappings.
    pub fn new(
        secret: Vec<u8>,
        patient_mappings: Vec<(String, String)>,
        uid_mappings: Vec<(String, String)>,
    ) -> Result<Self, DicomError> {
        if secret.len() < MIN_SECRET_BYTES {
            return Err(DicomError::SecretTooShort);
        }
        Ok(Self {
            secret,
            patients: Mapping::from_pairs(patient_mappings, "patient")?,
            uids: Mapping::from_pairs(uid_mappings, "UID")?,
        })
    }

    /// `secret_file.read_bytes().strip()`: strips ASCII whitespace.
    #[must_use]
    pub fn secret_from_file_bytes(bytes: &[u8]) -> Vec<u8> {
        // Python `bytes.strip()` also strips \x0b, unlike `u8::is_ascii_whitespace`.
        let is_space = |b: &u8| matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c);
        let start = bytes
            .iter()
            .position(|b| !is_space(b))
            .unwrap_or(bytes.len());
        let end = bytes
            .iter()
            .rposition(|b| !is_space(b))
            .map_or(start, |i| i + 1);
        bytes.get(start..end).unwrap_or_default().to_vec()
    }

    /// Current mappings, sorted by original.
    #[must_use]
    pub fn mappings(&self, kind: MappingKind) -> &BTreeMap<String, String> {
        match kind {
            MappingKind::Patient => &self.patients.forward,
            MappingKind::Uid => &self.uids.forward,
        }
    }

    fn digest(&self, namespace: &str, value: &str) -> Result<[u8; 32], DicomError> {
        let mut mac = HmacSha256::new_from_slice(&self.secret).map_err(|_| DicomError::Hmac)?;
        mac.update(namespace.as_bytes());
        mac.update(b":");
        mac.update(value.as_bytes());
        Ok(mac.finalize().into_bytes().into())
    }

    /// `patient_id`: `PAT_` + the first 32 hex digits of the HMAC.
    ///
    /// # Errors
    /// Empty identifiers and pseudonym collisions.
    pub fn patient_id(&mut self, original: &str) -> Result<String, DicomError> {
        let normalized = py_strip(original);
        if normalized.is_empty() {
            return Err(DicomError::EmptyIdentifier { label: "PatientID" });
        }
        if let Some(existing) = self.patients.forward.get(normalized) {
            return Ok(existing.clone());
        }
        let digest = self.digest("patient", normalized)?;
        let hex: String = digest
            .iter()
            .take(16)
            .map(|byte| format!("{byte:02x}"))
            .collect();
        let pseudonym = format!("PAT_{hex}");
        self.patients
            .insert_unique(normalized, pseudonym.clone(), MappingKind::Patient.label())?;
        Ok(pseudonym)
    }

    /// `uid`: `2.25.` + the first 16 HMAC bytes as a big-endian integer.
    ///
    /// # Errors
    /// Empty identifiers and pseudonym collisions.
    pub fn uid(&mut self, original: &str) -> Result<String, DicomError> {
        let normalized = py_strip(original);
        if normalized.is_empty() {
            return Err(DicomError::EmptyIdentifier { label: "UID" });
        }
        if let Some(existing) = self.uids.forward.get(normalized) {
            return Ok(existing.clone());
        }
        let digest = self.digest("uid", normalized)?;
        let mut head = [0_u8; 16];
        for (slot, byte) in head.iter_mut().zip(digest.iter()) {
            *slot = *byte;
        }
        let pseudonym = format!("2.25.{}", u128::from_be_bytes(head));
        self.uids
            .insert_unique(normalized, pseudonym.clone(), MappingKind::Uid.label())?;
        Ok(pseudonym)
    }

    /// `date_shift_days`: ±(1..=3650) days, keyed by the unstripped PatientID.
    ///
    /// # Errors
    /// Only HMAC initialisation defects.
    pub fn date_shift_days(&self, patient_id: &str) -> Result<i64, DicomError> {
        let digest = self.digest("date-shift", patient_id)?;
        let mut head = [0_u8; 4];
        for (slot, byte) in head.iter_mut().zip(digest.iter()) {
            *slot = *byte;
        }
        let value = u32::from_be_bytes(head);
        let magnitude = i64::from(value % 3650) + 1;
        Ok(if value & 1 == 1 {
            -magnitude
        } else {
            magnitude
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SECRET: &[u8; 32] = b"0123456789abcdef0123456789abcdef";

    fn registry() -> Result<PseudonymRegistry, DicomError> {
        PseudonymRegistry::new(SECRET.to_vec(), vec![], vec![])
    }

    #[test]
    fn golden_pseudonyms() -> Result<(), DicomError> {
        // Values computed with the Python implementation (hmac/hashlib).
        let mut reg = registry()?;
        assert_eq!(
            reg.patient_id(" PID-1 ")?,
            "PAT_bdaa9dbc7cd771687d48c1eff05d493e"
        );
        assert_eq!(
            reg.uid("1.2.3")?,
            "2.25.241028277342944690482036179399709979979"
        );
        assert_eq!(reg.date_shift_days("PID-1")?, -604);
        assert_eq!(reg.patient_id("PID-1")?, reg.patient_id("PID-1")?);
        assert_eq!(reg.mappings(MappingKind::Patient).len(), 1);
        Ok(())
    }

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|byte| format!("{byte:02x}")).collect()
    }

    #[test]
    fn hmac_sha256_known_answer_rfc4231_case_2() -> Result<(), DicomError> {
        // RFC 4231 section 4.3 (test case 2). Pins the HMAC-SHA256 primitive
        // across hmac/sha2/digest upgrades: a changed output would break
        // historical patient linkage.
        let mut mac = HmacSha256::new_from_slice(b"Jefe").map_err(|_| DicomError::Hmac)?;
        mac.update(b"what do ya want for nothing?");
        let tag: [u8; 32] = mac.finalize().into_bytes().into();
        assert_eq!(
            hex(&tag),
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );
        Ok(())
    }

    #[test]
    fn full_digest_known_answer() -> Result<(), DicomError> {
        // Full 32-byte tags for `namespace:value`, computed with Python
        // hmac/hashlib and with hmac 0.12.1 / sha2 0.10.9 before the upgrade.
        let reg = registry()?;
        assert_eq!(
            hex(&reg.digest("patient", "PID-1")?),
            "bdaa9dbc7cd771687d48c1eff05d493e0fbe088ef2f4f89ad005e61650fdfdcd"
        );
        assert_eq!(
            hex(&reg.digest("uid", "1.2.3")?),
            "b5545b90c72207df622a05cb016e754ba50cfabdcd98bb0a1e80ab5bb95ba099"
        );
        assert_eq!(
            hex(&reg.digest("date-shift", "PID-1")?),
            "7ace3511129ad3387b2e215721cd3795a51a71c2f0d2a25131315fb3ecd7f5e4"
        );
        Ok(())
    }

    #[test]
    fn rejects_invalid_input() -> Result<(), DicomError> {
        assert_eq!(
            PseudonymRegistry::new(vec![0; 31], vec![], vec![]).err(),
            Some(DicomError::SecretTooShort)
        );
        assert_eq!(
            registry()?.patient_id(" \x1c ").err(),
            Some(DicomError::EmptyIdentifier { label: "PatientID" })
        );
        assert_eq!(
            PseudonymRegistry::new(
                SECRET.to_vec(),
                vec![("a".into(), "x".into()), ("b".into(), "x".into())],
                vec![]
            )
            .err(),
            Some(DicomError::NotOneToOne { label: "patient" })
        );
        assert_eq!(
            PseudonymRegistry::new(SECRET.to_vec(), vec![], vec![("a".into(), " ".into())]).err(),
            Some(DicomError::EmptyMappingValue { label: "UID" })
        );
        Ok(())
    }

    #[test]
    fn collision_with_seeded_mapping_is_loud() -> Result<(), DicomError> {
        let mut seeded = registry()?;
        let pseudonym = seeded.uid("1.2.3")?;
        let mut reg =
            PseudonymRegistry::new(SECRET.to_vec(), vec![], vec![("9.9".into(), pseudonym)])?;
        assert!(matches!(
            reg.uid("1.2.3"),
            Err(DicomError::PseudonymCollision { .. })
        ));
        Ok(())
    }

    #[test]
    fn secret_strip_is_ascii_only() {
        assert_eq!(
            PseudonymRegistry::secret_from_file_bytes(b" \tkey\n\x0b"),
            b"key".to_vec()
        );
        assert_eq!(
            PseudonymRegistry::secret_from_file_bytes(b"\x1ckey"),
            b"\x1ckey".to_vec()
        );
    }
}
