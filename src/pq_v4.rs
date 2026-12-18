//! Post-quantum profiles for the v4 envelope. Keys belong to a single process.
use aes_gcm::{
    aead::{Aead, Payload},
    Aes256Gcm, KeyInit,
};
use hpke::{
    aead::{AeadCtxR, AesGcm256},
    kdf::HkdfSha256,
    kem::XWing,
    Deserializable, Kem, OpModeR, Serializable,
};
use ml_dsa::{Generate, Keypair, MlDsa65, MlDsa87, MlDsaParams, SigningKey};
use rand::rngs::SysRng;
use sha2::{Digest, Sha512};
use std::sync::Arc;

use crate::error::AppError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Profile {
    MlDsa65,
    MlDsa87,
}

impl Profile {
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "ml-dsa-65" => Some(Self::MlDsa65),
            "ml-dsa-87" => Some(Self::MlDsa87),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::MlDsa65 => "ml-dsa-65",
            Self::MlDsa87 => "ml-dsa-87",
        }
    }

    pub fn suite(self) -> u8 {
        match self {
            Self::MlDsa65 => 3,
            Self::MlDsa87 => 4,
        }
    }

    fn domain(self) -> &'static [u8] {
        match self {
            Self::MlDsa65 => b"nearai-ephemeral-xwing-ml-dsa-65-model-key-v1\0",
            Self::MlDsa87 => b"nearai-ephemeral-xwing-ml-dsa-87-model-key-v1\0",
        }
    }

    fn bind(
        self,
        mut hash: Sha512,
        encryption: &[u8],
        signing: &[u8],
        model: &str,
    ) -> anyhow::Result<Sha512> {
        let signing_len = match self {
            Self::MlDsa65 => 1952,
            Self::MlDsa87 => 2592,
        };
        anyhow::ensure!(
            encryption.len() == 1216 && signing.len() == signing_len,
            "invalid PQ public key length"
        );
        hash.update(self.domain());
        hash.update(encryption);
        hash.update(signing);
        hash.update(u32::try_from(model.len())?.to_be_bytes());
        hash.update(model.as_bytes());
        Ok(hash)
    }

    pub fn bundle(
        self,
        encryption: &[u8],
        signing: &[u8],
        model: &str,
    ) -> anyhow::Result<[u8; 64]> {
        let hash = Sha512::new_with_prefix(b"nearai-e2ee-bundle-v1\0");
        Ok(self
            .bind(hash, encryption, signing, model)?
            .finalize()
            .into())
    }

    pub fn report_data(
        self,
        encryption: &[u8],
        signing: &[u8],
        model: &str,
        nonce: &[u8; 32],
        tls: Option<&[u8]>,
    ) -> anyhow::Result<[u8; 64]> {
        let mut hash = self.bind(Sha512::new(), encryption, signing, model)?;
        match tls {
            None => hash.update([0]),
            Some(fp) => {
                anyhow::ensure!(fp.len() == 32, "invalid TLS fingerprint");
                hash.update([1]);
                hash.update(fp);
            }
        }
        hash.update(nonce);
        Ok(hash.finalize().into())
    }
}

pub struct Keys {
    secret: <XWing as Kem>::PrivateKey,
    pub encryption_public_key: String,
    signing_65: SigningKey<MlDsa65>,
    signing_87: SigningKey<MlDsa87>,
    identity_65: Identity,
    identity_87: Identity,
}

struct Identity {
    public_key: String,
    address: String,
    digest: [u8; 64],
}

impl Identity {
    fn new(bytes: &[u8]) -> Self {
        let digest = Sha512::digest(bytes).into();
        Self {
            public_key: hex::encode(bytes),
            address: hex::encode(digest),
            digest,
        }
    }
}

impl Keys {
    pub fn generate() -> Self {
        let (secret, public) = XWing::gen_keypair();
        let signing_65 = SigningKey::<MlDsa65>::generate();
        let signing_87 = SigningKey::<MlDsa87>::generate();
        Self {
            secret,
            encryption_public_key: hex::encode(public.to_bytes()),
            identity_65: Identity::new(&signing_65.verifying_key().encode()),
            identity_87: Identity::new(&signing_87.verifying_key().encode()),
            signing_65,
            signing_87,
        }
    }

    pub fn identity(&self, profile: Profile) -> (&str, &[u8], &str) {
        let id = match profile {
            Profile::MlDsa65 => &self.identity_65,
            Profile::MlDsa87 => &self.identity_87,
        };
        (&id.address, &id.digest, &id.public_key)
    }

    pub fn bundle(&self, profile: Profile, model: &str) -> anyhow::Result<[u8; 64]> {
        let public = hex::decode(&self.encryption_public_key)?;
        let signing = hex::decode(self.identity(profile).2)?;
        profile.bundle(&public, &signing, model)
    }

    pub fn sign(&self, profile: Profile, bytes: &[u8]) -> anyhow::Result<String> {
        fn sign_hex<P: MlDsaParams>(key: &SigningKey<P>, bytes: &[u8]) -> anyhow::Result<String> {
            let signature = key
                .expanded_key()
                .sign_randomized(bytes, &[], &mut SysRng)?;
            Ok(hex::encode(signature.encode()))
        }

        match profile {
            Profile::MlDsa65 => sign_hex(&self.signing_65, bytes),
            Profile::MlDsa87 => sign_hex(&self.signing_87, bytes),
        }
    }

    pub(crate) fn open(
        &self,
        data: &[u8],
        aad: &[u8],
    ) -> Result<(Vec<u8>, Arc<Receiver>), AppError> {
        let invalid = || AppError::BadRequest("Decryption failed".into());
        let (enc, body) = data
            .split_at_checked(<XWing as Kem>::EncappedKey::size())
            .ok_or_else(invalid)?;
        let enc = <XWing as Kem>::EncappedKey::from_bytes(enc).map_err(|_| invalid())?;
        let mut receiver = hpke::setup_receiver::<AesGcm256, HkdfSha256, XWing>(
            &OpModeR::Base,
            &self.secret,
            &enc,
            aad,
        )
        .map_err(|_| invalid())?;
        let frame = receiver.open(body, aad).map_err(|_| invalid())?;
        Ok((frame, Arc::new(receiver)))
    }
}

pub(crate) type Receiver = AeadCtxR<AesGcm256, HkdfSha256, XWing>;

pub(crate) fn export<const N: usize>(
    receiver: &Receiver,
    label: &[u8],
    suite: u8,
    id: &[u8; 16],
    salt: &[u8; 16],
) -> Result<[u8; N], AppError> {
    let mut out = [0; N];
    let info = [label, &[suite], id, salt].concat();
    receiver
        .export(&info, &mut out)
        .map_err(|_| AppError::Internal(anyhow::anyhow!("HPKE export failed")))?;
    Ok(out)
}

pub(crate) fn seal_response(
    key: &[u8; 32],
    mut nonce: [u8; 12],
    salt: &[u8; 16],
    seq: u64,
    frame: &[u8],
    aad: &[u8],
) -> Result<Vec<u8>, AppError> {
    if seq >= u64::from(u32::MAX) {
        return Err(AppError::Internal(anyhow::anyhow!(
            "Response sequence exhausted"
        )));
    }
    for (dst, src) in nonce[4..].iter_mut().zip(seq.to_be_bytes()) {
        *dst ^= src;
    }
    let ciphertext = Aes256Gcm::new(key.into())
        .encrypt(&nonce.into(), Payload { msg: frame, aad })
        .map_err(|_| AppError::Internal(anyhow::anyhow!("Response encryption failed")))?;
    Ok([salt.as_slice(), &ciphertext].concat())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_hpke_transcripts() {
        use crate::encryption::v4::{build_response_aad, FrameKind};
        let cases: Vec<serde_json::Value> =
            serde_json::from_str(include_str!("../test-fixtures/pq-interop.json")).unwrap();

        for case in cases {
            let bytes = |key: &str| hex::decode(case[key].as_str().unwrap()).unwrap();
            let sk = <XWing as Kem>::PrivateKey::from_bytes(&bytes("xwing_seed")).unwrap();
            let enc = <XWing as Kem>::EncappedKey::from_bytes(&bytes("enc")).unwrap();
            let aad = bytes("request_info");
            let mut receiver = hpke::setup_receiver::<AesGcm256, HkdfSha256, XWing>(
                &OpModeR::Base,
                &sk,
                &enc,
                &aad,
            )
            .unwrap();

            assert_eq!(
                XWing::sk_to_pk(&sk).to_bytes().as_slice(),
                bytes("public_key")
            );
            assert_eq!(
                XWing::decap(&sk, None, &enc).unwrap().0.as_slice(),
                bytes("secret")
            );
            assert_eq!(
                receiver.open(&bytes("request_ciphertext"), &aad).unwrap(),
                bytes("request_frame")
            );

            let pin = bytes("pin");
            let id = [0x42; 16];
            let salt = bytes("salt").try_into().unwrap();
            let key = export::<32>(
                &receiver,
                b"nearai-e2ee-response-key-v4\0",
                pin[0],
                &id,
                &salt,
            )
            .unwrap();
            let base = export::<12>(
                &receiver,
                b"nearai-e2ee-response-nonce-v4\0",
                pin[0],
                &id,
                &salt,
            )
            .unwrap();
            let mut cache = [0; 32];
            receiver
                .export(b"nearai-e2ee-cache-v4", &mut cache)
                .unwrap();

            assert_eq!(key.as_slice(), bytes("key"));
            assert_eq!(base.as_slice(), bytes("nonce"));
            assert_eq!(cache.as_slice(), bytes("cache"));

            for frame in case["frames"].as_array().unwrap() {
                let seq = frame["seq"].as_u64().unwrap();
                let kind = match frame["field"].as_str().unwrap() {
                    "encrypted_event" => FrameKind::StreamEvent,
                    "encrypted_end" => FrameKind::StreamEnd,
                    "encrypted_response" => FrameKind::Response,
                    _ => panic!("unknown frame"),
                };
                let aad = build_response_aad(
                    pin[0],
                    &pin[1..],
                    &id,
                    &salt,
                    case["path"].as_str().unwrap(),
                    case["stream"].as_bool().unwrap(),
                    kind,
                    seq,
                    !matches!(kind, FrameKind::StreamEvent),
                );
                let msg = hex::decode(frame["frame"].as_str().unwrap()).unwrap();
                let sealed = seal_response(&key, base, &salt, seq, &msg, &aad).unwrap();

                assert_eq!(hex::encode(aad), frame["aad"]);
                assert_eq!(hex::encode(&sealed[16..]), frame["ciphertext"]);
            }

            assert!(seal_response(&key, base, &salt, u64::from(u32::MAX), &[], &[]).is_err());
        }
    }

    #[test]
    fn check_pq_bindings() {
        let cases: Vec<serde_json::Value> =
            serde_json::from_str(include_str!("../test-fixtures/pq-v4.json")).unwrap();
        for case in cases {
            let profile = Profile::parse(case["algorithm"].as_str().unwrap()).unwrap();
            let signing = vec![0x22; case["signing_size"].as_u64().unwrap() as usize];
            let encryption = [0x11; 1216];
            let model = case["model"].as_str().unwrap();
            let tls = case["tls"].as_bool().unwrap().then_some([0x44; 32]);
            let nonce = [0x33; 32];

            let report = profile
                .report_data(
                    &encryption,
                    &signing,
                    model,
                    &nonce,
                    tls.as_ref().map(|fp| fp.as_slice()),
                )
                .unwrap();
            let digest = profile.bundle(&encryption, &signing, model).unwrap();
            let pin = format!("{:02x}{}", profile.suite(), hex::encode(digest));

            assert_eq!(hex::encode(report), case["report_data"]);
            assert_eq!(pin, case["pin"]);
            assert!(profile.bundle(&encryption, &signing[1..], model).is_err());
            assert!(profile.bundle(&encryption[1..], &signing, model).is_err());
            assert_ne!(
                profile.bundle(&encryption, &signing, "other").unwrap(),
                digest
            );
        }
    }
}
