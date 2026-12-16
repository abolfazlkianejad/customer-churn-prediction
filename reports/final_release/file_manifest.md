# Project File Manifest — SmartPredict Customer Churn Dashboard

- **Archive:** `customer-churn-dashboard-final.zip`
- **Total Included Files:** `77`
- **Repository Sync Note:** Generated from a standalone workspace (`.git/` is absent; no commits or pushes were performed).
- **Verification Status:** `npm test` (`25/25` passed), `npm run lint` (`tsc --noEmit` exited `0`), `npm run build` (`vite build` exited `0`). Live authenticated Render API scoring remains blocked without `SMARTPREDICT_API_KEY`.

## Excluded Categories
- `node_modules/` (install locally via `npm install`)
- `dist/` (build locally via `npm run build`)
- `.aistudio/` (internal workspace/agent metadata)
- `.env` and `.env.*` secret files (`.env.example` is preserved with empty `SMARTPREDICT_API_KEY=`)
- Temporary, OS, cache, and archive files (`*.zip`, `*.log`, `*.tmp`, `*.bak`, `.DS_Store`, `__pycache__/`, etc.)

## Complete Included File List

| # | Path | Category | Size (bytes) | SHA-256 |
|---:|---|---|---:|---|
| 1 | `.dockerignore` | Root Config / Entry | 990 | `8303ba7d32a95a435198e91afbf5c712b6788007c2de0b84b275456961e4d898` |
| 2 | `.env.example` | Root Config / Entry | 861 | `6433838e68a6e95b2daec2ffdd211d12d0ce81e59fa954e0075dc97ea49fc63a` |
| 3 | `.gitignore` | Root Config / Entry | 974 | `8b3114b56fe93dc4c2f10058a6f0bb5e635c9556e9cf80cd57241440f68a855f` |
| 4 | `Dockerfile` | Root Config / Entry | 2724 | `a767b4b76aab89c50158f5f12cf1fd42aa694c06a5a2982cc2f4b54c81da6e74` |
| 5 | `README.md` | Root Config / Entry | 17917 | `24cbd26f4a80b9ca2075600314cf90ae2d7b31aa4201d0afaca3234d8a030d67` |
| 6 | `bun.lock` | Root Config / Entry | 50071 | `a7b15aca5d4a3b6f3218d469a57857f771452692e3112732627d5076fb653b8b` |
| 7 | `configs/data.yaml` | Model & Dataset Config | 2184 | `01c8ca926f4af63e0840cfceacb9ac5829633cf44e6646ff842106589b0031a5` |
| 8 | `configs/train.yaml` | Model & Dataset Config | 4618 | `cc1e2b14669ba93bea69668f10204716902c480da5dc420f0a2f6a0120f0b3e2` |
| 9 | `deployment/bundle/models/best_model.joblib` | Artifact Bundle | 307876 | `92b3f6d6975a1582226a3de16c0c29d1fff92bd11035d9f54a61b638474000c2` |
| 10 | `deployment/bundle/models/model_metadata.json` | Artifact Bundle | 12437 | `394e3caef006dd777764071a5a53b7a3e37c194976be63f0ed19fb1f7a3cd333` |
| 11 | `deployment/bundle/models/preprocessing_pipeline.joblib` | Artifact Bundle | 7469 | `56166a0a2ac2b0131872af697a91a8428cbb0803e4ce7734b1c7a08acdea448f` |
| 12 | `deployment/bundle/reports/final_test_report.json` | Artifact Bundle | 3625 | `d70bcf6336ec96b6406660b6d36faca4b8d6bd598dc5cf6dbcf8b9edbf9c8d40` |
| 13 | `deployment/bundle/reports/model_comparison.json` | Artifact Bundle | 4792 | `70f55dab947b6e25cd6b4bb328e7e81b98d75dc7319cea58e65aed20390f0511` |
| 14 | `docker-compose.yml` | Root Config / Entry | 1433 | `d3af8d79beba5b4bfa958539b1a46c997ddd27ad268119f31eb1c6c2af6d1cbb` |
| 15 | `docs/api.md` | Documentation & Screenshots | 9285 | `adcd78a0b5348192c59bb0a955238d5a270ed5abc3d4f91e17ffc91368007165` |
| 16 | `docs/architecture.md` | Documentation & Screenshots | 9062 | `2994ae50a82e9897c3ea48b59b7c0f0cade7a74957e8ad0cc9b6213466ac5752` |
| 17 | `docs/dashboard.md` | Documentation & Screenshots | 10254 | `3c6d4b105a3d05252e30986ec8b45ab99360e2dec7c08a2b848356af8340563b` |
| 18 | `docs/docker.md` | Documentation & Screenshots | 9989 | `0d7937c27c07393ec3a0f074f047f8ea7069fcad435d8e0ebfb28413306ac227` |
| 19 | `docs/images/batch-prediction.png` | Documentation & Screenshots | 133869 | `f4c5bea7aab2c92c1a304fd5ddd0b1327f7eaca721bcc9ec9cfab4c4f74198ee` |
| 20 | `docs/images/dashboard-overview.png` | Documentation & Screenshots | 125047 | `c09a741db88e48ecfee46f0b7db9f469eb43748c1c9131ea468a783850088863` |
| 21 | `docs/images/model-information.png` | Documentation & Screenshots | 99092 | `c4a0f6b523ec67abba0fbaaa687ff3db65654f17619bd9341eb40bc94ef01435` |
| 22 | `docs/images/prediction-result.png` | Documentation & Screenshots | 78918 | `b3d60738979db78e54cfd08fa0dcf08ca08717cf7d463b75cbb88485b04fc3d8` |
| 23 | `docs/images/single-prediction.png` | Documentation & Screenshots | 90874 | `807db12845f18cf1c9ff23bf99fc6e6a7afab5a9b76c99953a3caa5cd2a58f14` |
| 24 | `docs/model_evaluation.md` | Documentation & Screenshots | 11091 | `acb2b347d48fc241b49d58a59ad4767624b444148d316305d397f7f416e17a64` |
| 25 | `index.html` | Root Config / Entry | 798 | `fe9354d76407a64a882b24176f37d8bd691c1d5395c4fd22f8ba6662cf51e33c` |
| 26 | `metadata.json` | Root Config / Entry | 178 | `babf4fde2c54ca57ac2f246744b49ab9863d34a12a4c9228404303da87373ae5` |
| 27 | `package.json` | Root Config / Entry | 834 | `085fef9cf2fd69469019a7d67d7f4e4207d9074b3ab4b046ce6f5196cee8d8ae` |
| 28 | `reports/c11_1/api_integration_audit.md` | Historical Reports | 6374 | `b5e6cd9992a4936cbd4286f24a46e54ab604a54350612378f470a939f661470a` |
| 29 | `reports/c11_1/api_reliability_report.md` | Historical Reports | 4460 | `390e26206afa532ecd4a131995122e2ca7bd68a51752e03a77f652906d333fa6` |
| 30 | `reports/c11_1/testing_report.md` | Historical Reports | 2812 | `374ccb722c5611e5d51c495cf4f79a4f0b92669251bfc57ad236b589ef9ef31b` |
| 31 | `reports/c12/api_integration_report.md` | Historical Reports | 2899 | `26158632bb0d42a7e29bfe7a72e47c213f2ee56eb555a6ebc9f2fd22502e64d7` |
| 32 | `reports/c12/architecture_audit.md` | Historical Reports | 3582 | `b20e98b7ed2293cff4440b00c2f75f5927b9d40c85173da8004447623f8d584f` |
| 33 | `reports/c12/dashboard_quality_report.md` | Historical Reports | 2682 | `de13af158450608556919061f29bf890f12f23860a813a8bdcec7fa5789dcaa7` |
| 34 | `reports/c12/deployment_readiness.md` | Historical Reports | 2737 | `0f0cea6fdb90daecfd2649e64d6219fd1fdf35446fe7bb8270baf3ada72a1ae1` |
| 35 | `reports/c12/final_release_report.md` | Historical Reports | 3438 | `c95a037686d9528ed7bc58fde9f7879b94e30c5c06aee782a568da1fa8d056a8` |
| 36 | `reports/c12/security_audit.md` | Historical Reports | 4839 | `2b484caa90a439030d7ddf9e2533280dbf4704720bc8474f6e37d89577037870` |
| 37 | `reports/c12/testing_report.md` | Historical Reports | 4182 | `f70e4944c63d0906c611c0ad5b53a3e0d56fc760c8701cdf3ced1ddf73c4ddcb` |
| 38 | `reports/deployment/cloud_deployment_preparation.md` | Historical Reports | 18485 | `55498432f482d0cceb789f1aee76cc657fe1be6541a676ffead35641f0341951` |
| 39 | `reports/deployment/render_packaging_root_cause.md` | Historical Reports | 18174 | `3db909dccc0431dc9e50424d76cb6c3700fc04a2ef2f0209d01b2a95942f408b` |
| 40 | `reports/final_release/FINAL_REPORT.md` | Final Release Reports | 7454 | `2817b1aeb2140adfd611aca2c5f381e0e880f3b9d5322d07bc7510c7153f90ea` |
| 41 | `reports/final_release/final_api_verification.md` | Final Release Reports | 3032 | `3bd5043556319c2258704ef66378b5b7f159df39598025f14425d0f6ebabca0b` |
| 42 | `reports/final_release/final_architecture_review.md` | Final Release Reports | 2343 | `bf0b370eabf625be45ccc5994d07d0da8573d93a5d8994f0bd56415379f60881` |
| 43 | `reports/final_release/final_deployment_guide.md` | Final Release Reports | 3112 | `f62ab5c3ecb366d84de889854ab8d5599d9b36de392995eb47fbf09161a21d7d` |
| 44 | `reports/final_release/final_qa_results.md` | Final Release Reports | 2910 | `b9064ff43473a9a43718d7c1952e6d1ae24de52da7cd58d34a361f1c02cbe6ea` |
| 45 | `reports/final_release/final_release_checklist.md` | Final Release Reports | 2464 | `e31bed9d027097c1f6756a9c0c188c06a7258d92c9192512e5f3460d0b21d09c` |
| 46 | `reports/final_release/final_security_review.md` | Final Release Reports | 3834 | `96e3d01d6ee6bd0755ecddf21618d9040af2f49f7d1415f9e3c3d4c7bf0ed032` |
| 47 | `server.ts` | Root Config / Entry | 2390 | `7a13122d1f7f3bb27278884ed15874a4bca36d18394878a339cd2052b27b2775` |
| 48 | `src/client/App.tsx` | Client (React/TS) | 869 | `5b51825a5fbe6025fe0c13f5128f563f31a3618e90dbc02ee8266e2f57b6d1ab` |
| 49 | `src/client/api.ts` | Client (React/TS) | 11378 | `d5ad217fe2f1361b6fec395b0dc81a4d94444185427ab8098148f8b854739c7a` |
| 50 | `src/client/batch.ts` | Client (React/TS) | 15214 | `67a4ea906fd580e3b9aa16fedffce43169d2f112683651025a15e8427fc99428` |
| 51 | `src/client/components/Layout.tsx` | Client (React/TS) | 4982 | `bc72204fb0abb64fd3d08a0881a20b787def6d01f09dee57d5a1679e95ea9a47` |
| 52 | `src/client/components/Metrics.tsx` | Client (React/TS) | 3941 | `844b266511d2139efba3c73417d19a8c99d37d250e0e17be9cbd024c935f6612` |
| 53 | `src/client/index.css` | Client (React/TS) | 213 | `59a6f31933de1d18dcd6019a8c46363125e1aab1d0727ca43c3d4214839cbc32` |
| 54 | `src/client/logic.ts` | Client (React/TS) | 6520 | `9eaaf2ec5ae5bbbb6d0c1bc565d61b2932e620d7ffa419ed36e5dd4acda83b4c` |
| 55 | `src/client/main.tsx` | Client (React/TS) | 235 | `a8bd5a2455a87d88d3f8f1a930389b7a35bb8ffae0fe5581e6b7739cefc00254` |
| 56 | `src/client/pages/ApiStatusPage.tsx` | Client (React/TS) | 8978 | `76d3950b118395e6436e4c3eac034c6309cd49f6cf8115cfd59689e64c06e729` |
| 57 | `src/client/pages/BatchPredictionPage.tsx` | Client (React/TS) | 25462 | `185a07cb0b6b45b74be6f76b553ffc3835bfcfbfc493f95c67ba3184714c732b` |
| 58 | `src/client/pages/CustomerPredictionPage.tsx` | Client (React/TS) | 14268 | `f36c8a90106888c19eaf13770d0a3bfb3ba095d90fd32984a79b710c32b73888` |
| 59 | `src/client/pages/ModelInfoPage.tsx` | Client (React/TS) | 7029 | `67b63ef92fee34043cfd25b347a09b755731657644c2017b98d5e4e56a2c4e7e` |
| 60 | `src/client/pages/OverviewPage.tsx` | Client (React/TS) | 12445 | `03b09b5f8eb62c031f0e2a60a0071daf69a98ca43df04c91ab3a87db475b695a` |
| 61 | `src/client/vite-env.d.ts` | Client (React/TS) | 38 | `65996936fbb042915f7b74a200fcdde7e410f32a669b1ab9597cfaa4b0faddb5` |
| 62 | `src/server/app.ts` | Server BFF (Express/TS) | 20667 | `d6d562e54606b15a794acccd90763fc71952b9d014117fd02cace23a2e4e242b` |
| 63 | `src/server/artifacts.ts` | Server BFF (Express/TS) | 8186 | `a19f86a37fb512203d328c059a247e709862e7c04143021b9b587ae6bce99890` |
| 64 | `src/server/config.ts` | Server BFF (Express/TS) | 8235 | `525f3c1420e852893689cf661101b1a90712335a5143484923f46d7f43798bcc` |
| 65 | `src/server/inference.ts` | Server BFF (Express/TS) | 4637 | `85024dfdd45273ce232bee29093fee3e9c2138a4c10f1ba3745a6981a13f5641` |
| 66 | `src/server/rateLimit.ts` | Server BFF (Express/TS) | 2223 | `96d437ad80b046a04749b2a141c2bd2f2a69df0629f5f7452863124b557052d5` |
| 67 | `src/server/responseValidators.ts` | Server BFF (Express/TS) | 4020 | `57d2467e7c5d4e8edd32c8be7dd80038c8d5679611cd485e9aa19293dcd1aa41` |
| 68 | `src/server/types.ts` | Server BFF (Express/TS) | 2866 | `938538f8d70c75347962e477ca9b79f50c47ffb9630b1abbbd60f9b1c0feabb3` |
| 69 | `src/server/upstreamClient.ts` | Server BFF (Express/TS) | 14591 | `5bf891a84d82996c60cc4ecb28a5fb8b8e023039f8331a1f1160007bb57954d4` |
| 70 | `tests/batchAndLogic.test.ts` | Tests | 6060 | `702b737f8670a0ad5f0b5f98d9e5a70df0911eb148d55cd3ee642966f82983a4` |
| 71 | `tests/clientApi.test.ts` | Tests | 4555 | `b8c6a7d69da20581e261c6dd902e1b3d64108e2b85cf6c0e8bd0311efd26ec05` |
| 72 | `tests/config.test.ts` | Tests | 3429 | `365e8025012aaedf4f5a115a9a6a761ee4b58a0cecadd8d9300a4a9a1fca3f1c` |
| 73 | `tests/serverEndpoints.test.ts` | Tests | 12680 | `4935862f919d78cad52054c6cc10e9bb732d830780de8f33853c9999af9924dd` |
| 74 | `tests/upstreamClient.test.ts` | Tests | 6752 | `ea6195a3da77de452f5f230eccdec3a544d2d526d6a0f03db8f79ece6255ab34` |
| 75 | `tsconfig.json` | Root Config / Entry | 469 | `69772334985b8a729a42ed04b2c08ada4cb8d3dc624253c279a5853b1a2fde42` |
| 76 | `vite.config.ts` | Root Config / Entry | 333 | `549ed2d046ce08d038313f2dfe8c44d1d4f705d717caa613455bd79504423334` |
| 77 | `reports/final_release/file_manifest.md` | Final Release Reports | (self) | `(self-referential manifest)` |
