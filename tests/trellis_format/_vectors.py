"""Golden Trellis v3 decode vectors encoded by ``piper_kernels.trellis``.

Each vector is one seeded block encoded into little-endian bitstreams with four
trailing wrap guard bytes per 4B-aligned block, uint8 UE4M4 scale code, and
expected INT8 values from the portable decode reference.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ResearchVector:
    """One encoded block: layout, UE4M4 scale code, stream and expected INT8 values."""

    block_size: int
    block_bits: int
    scale_code: int
    bitstream_hex: str
    values_hex: str


RESEARCH_VECTORS = (
    ResearchVector(
        256,
        768,
        216,
        (
            "b35747c0fb5e5c01bd80592d28695cdb24bcedef2a3aa9e494f21ee958729e9c9ef4cdd29cd5dd8a"
            "9e0e3d45cc0bb44ba0b432151a640790f4575cab717bbb001f9e6d92010bae9b2fd74f91c5b61d0b"
            "0c057bb758c892024dbb29868aeaa333b35747c0"
        ),
        (
            "130da4e6cec1a4f2dde551b1390af468ee3035d5ef6a07b9012ab7a55b2d0f3740ed3439fe5b14b5"
            "f8391eee282f344d96fd87bfe4ffe672f8f5420656f42416763e252adb2befceb7042c0f2d671e23"
            "56264ecb3cd2d1f9da1509f43e3d4a0ced3c751ddec6cfde1f3a3cfdac2e642e6a3419b6316f561d"
            "e71638f7102c547f561b0e57f013297c3085cee72719d3dcca95c50f3ffe5081b6deb2c40628cd00"
            "ee13ba6d07f31aebd3201dbbc7f7d5dedeb62cdb51e32ae2f6e94edc6f77df1b3eecf30d33e4cc1b"
            "ce34ade1ebf7fa2d231f25e76731084bc2140432d92ee4bf478a1bc816002e107bf1fc22c76630f8"
            "f6dcc1fde2fe03353925dceb3e19e7d0"
        ),
    ),
    ResearchVector(
        256,
        896,
        216,
        (
            "6d89bd1e0ee3cce80e5b63b598848dc5bebd571d5f8ce6f8fc5541c0d244a5cc31e8b4190efe41f5"
            "c9126ac0a7e227c5d016477715c3604ab25df2a3522fb81d86b0613c656e239e9cf1283634d3bceb"
            "20b21176348c7aeef42aa5068257e6f34995c08d98a8b41b790572e4c0c4d1e66d89bd1e"
        ),
        (
            "f553c558444420aecc0b60c403f719ba11f0f9fa8d21dc30c4ec00fbd9115c9f16ed2eb024f2d220"
            "d894cbc445cea821a79438d5021822fbf5be2ddc0623a26efce1123433a59addfad00be5ce45165a"
            "05360d0ffefa9728f642d6f8e5f4a8e4f25d9adfe1385451173d12b8d1e69bd93e40afc2812322d7"
            "f4f88d1b5d2e1008e61502fdb685c7041f5103d5b5e0ccb1703133351cf08e2af23d2a14e53f582a"
            "274c0a751122131f29ffb5c904ed5e090fffd7eb10eae7dff024c325ee0fbabe0e05e8e52208fc23"
            "fc30f10854f1c0814eed03cb0fe323ef08e50f2bebfb4b65ef5cc90a0fe2eb0327a61e29d80952d8"
            "39e70adaf128f2140ffd22819cba152a"
        ),
    ),
    ResearchVector(
        256,
        1024,
        214,
        (
            "67c1fbae78a894bc301acdb53502284649856a6375ba663f7a6ad99d6627e0e7ed567ef7f9f2f439"
            "6588a82bb947f634877b91d3bf5a353f292cf9c25af7a5506d109f223bd955ebd3ad9abfa3f85b40"
            "13c726aa05cea8e3e104105311d1e0294791b53fc1eeab86c6ed89f27f8a6387c211c327e4f7cb40"
            "35635fed13176af867c1fbae"
        ),
        (
            "15ddfb3e1529ee16f0da2fe738e100d5f4920602642ac8fcabb950ed50f3b33b2ce2453918b738fe"
            "cd37feebfdc402f121f2d87bd3e9a8eedc0ffa77231881dc9c29c9d6fd4105e6d6f3fec70aece6a0"
            "08c4ecc3172c10030cf2debf11f1de68e05ee439ed255ffbf2090fab95d10b0f14fe0fe444ceeb16"
            "ef28152c3e321949e452f16fe7cde3c5fe0bc727da0c3a0c30e8faba2518c0e6e8d146e7f4d73b4a"
            "05bac61602f3bae9f525d1baf111d3c0fa0e66ae29e0fb40d5bf35dd58ff2e2932d931e826dd4a7d"
            "fc2dc2270e9821f268e881bef144a91debfc10df0ff328581de912c223e6b7b8d9eaf9f4da2f0b3"
            "e9bcd4de41904bf53542ce7aeafd9d30a"
        ),
    ),
    ResearchVector(
        256,
        1120,
        216,
        (
            "1d5d45908c52523cfcb132a163d96b23979924eb2d8e78df038de0ee79fa70dedad047855e072144"
            "e7189350ee0588c2f8538efb79c44d5951c967981fd28074e80403128e88cb6b54219534b8ebe9ae"
            "d094bd494c4fc74ff34ec03591da3027ccdc0a90db1daa082f88e29e9633f3cc9b8cb5d7f700e858"
            "313844fa8d44d97374e3df5495d8cf6162e694b21d5d4590"
        ),
        (
            "d7f422fde0d119cdf13302f1fdc4e015e7ded829db08c44be828a29d01f941cd20c6e3e0ac4f4ee6"
            "a6510150baccab48eefa711b00f4df2d66f647e6bc09242009502ec9308ee52c2e54053cfb57fadf"
            "25c82097f1292015401d3c4e05152de6dc25101c60cde87f93f0dd053b20f981fb2e98acd9aa5838"
            "8408d2dfed00824c4b49e1d7f902827ba8fc6676d03505f1151dce28d1f4fffeb2f3164e2bf3aa10"
            "37192efa6a7f315e1044bcc4f2ce1715a5f1d07fc2f9b8e6bfcdd07fbfb8048181d51c51f414dfda"
            "10bb58f162e5f23212e6418121a0be004d0720f50230fcf822ecccceb8e4f8e8f4ed440bf402def1"
            "e42ce6441b5ac2fa36d3f8248e212909"
        ),
    ),
    ResearchVector(
        224,
        992,
        214,
        (
            "020b1f45efb3c70e5fb4f1423555c848bc14786e7a970c5ae763c3305647353cb32568160012dce1"
            "dc5ae4ab407922ba0a97511f79b92f53fd4be2a93293e589ab4b90103c515b799daa69faef5a076a"
            "3e7ef44de29321079a97ed6fbc0d0cf3820dc697186e4bb381f21761219e10dc3a711dfbe9849437"
            "ac4e4164020b1f45"
        ),
        (
            "581a0e0bbd1a1a26c637890f45d33a3700dffcca1336df0f4d10f4b144220cd86fdc651ce8e12950"
            "03d29addde9a250ef9003af62815e8083694ebf90bf90be01ad7bda4e6070fddfca1a54409558159"
            "1ff5c98feae6f735aad0d9be341e1f1c32143ef33ef415e6f42ac0c9fbc40f0cadd5b9080214c50"
            "5d723e0dc280a66d7eee8f73d55e74df7b7e8040325ead2a421f1ca3e2d0d1dd027e2d10b1b1ceb6"
            "3262cd405befa2af4e7bd8f664201f3cbaaeb2e510df1f223480b093ac831f45825caf545edf4ea1"
            "9fae3e732f2010cba03db0a6000f1cef801fec5e00bd4114d"
        ),
    ),
    ResearchVector(
        256,
        1408,
        216,
        (
            "e323135977688473eaa91fdedb2f1de1e9bde5e6c05946791f9ea2384b626139e9dc69e4dd0aa0ba"
            "512ea7d2f5c8f449496cc13384df9964b74c73d82e91c0b5e5ed5703d9de1f61f823c08a49b4ae7a"
            "80cdd67c91deb473f77c34dc21af8c7c9e07cc2b6533060957f7e25c4682631a0e1f713684b6bc99"
            "7f92a1a9b008aef78944ee65698ae21c6139e8042bf85d4503d25687254528d011b0199543978be4"
            "a4d274de9658a41e96e31d5d86e20fdee3231359"
        ),
        (
            "083fca7ef8e819f6f73fe6a0e6f50fb569092ec931f0c211481856120850b212f5235efad9ac040b"
            "32bbc2ee171bdc4a291d2deb08390eecfd37eb50501b3e5124e42cf32c6909f4b964c4e2bb0bf508"
            "b6f0e85b1f40f419c1d852e7fcec09fc94eab6f90eda0554f40e21e8dfb3c1151834fb58f70bcf0d"
            "38f13cdb55ab0cbddd32cfb51324c2eea6e538e6f4f4ddb4c4521f01d0a4cca6e3eaf6fa22deb20"
            "63fe8d74be0f93e984585fcfc08cab9f1e534d667d558205d40b16013e64bdb7c5bac04df14c40d1"
            "8361cb6d950c85bfbbd0f5069aa1cbcdffec1fddb1023e050347f3c1b5b2b28850721460cf6f5dd1"
            "d40c981a5f8f61e2bec1a1a160996d715"
        ),
    ),
    ResearchVector(
        256,
        1536,
        215,
        (
            "5c91e39adfe932ea3b7a70637574ba20f80e0afbc928d3b887ac9faf3fbb63e6e0feec3316864ede"
            "71423a2e26f410f623e9382ce310bba1ab40f67f9f9cb51a27ffd729429efa72a3c30cacc06a3f8e"
            "831339a82a00cbd31e8fbce7f74bf08b7400392cd91e74aa80274dc2e08f1f1c421cb633567b1663"
            "3da21456d16c7ef9e95c99b6b75fba064d42bf58183faa015f1c44630d8499af54774fbe0ad92365"
            "1d7441634c459667e0092f63d3a5f35f3a4b9f1576f2d0bf0dd2f30b645ee1865c91e39a"
        ),
        (
            "0703694017c6483c26d3fd14140c2b10f7220be5b2d514b817091b36171d2df54099ffee35ba36ce"
            "c6e1d222ba08dfbc0118fc0b2fca2dbc0a42e032d30e262fcf36fa4425a1e9312700e4becddc9d07"
            "b865b12aa8eda5586f6edd9f49f6cf2b2801140ec011f72d6b3c341bcaef4de801d5fd1c36810d1c"
            "172de9f801ba1c81fa24d724c3edc9cc1259fff145f5f20920bb0ee1fd14d63e06f4c033f4dcfc14"
            "40c3447af62513b8341a3541d5771fbdf6e001f631f5b3f614b51a1beb9a95335f9e0b49e181d745"
            "1206f6f8b22812d2eefa65e11311134534440f1a2d0d81de0ff4e61a31bddfdf2cfd0d220a0f81cf"
            "57f4cae50f4f3d053d94d5b11ad233fd"
        ),
    ),
)
