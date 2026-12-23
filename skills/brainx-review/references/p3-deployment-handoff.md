# P3 部署签署交接

面向本次研究的运营方、授权方、执行后端和独立评审人。验收对象为冻结的线性电压衰减研究记录和同源资格检查。

## 运营方填写

| 项目 | 实际值 |
|---|---|
| 研究工作区路径 | 待填写 |
| 研究作者 principal | 待填写 |
| 运营方管理的 trust.json 路径 | 待填写 |
| 授权截止时间，ISO 8601 并带时区 | 待填写 |
| 授权方 principal 和 OpenSSH 公钥 | 待填写 |
| 执行后端 principal 和 OpenSSH 公钥 | 待填写 |
| 独立评审人 principal 和 OpenSSH 公钥 | 待填写 |

复制 [trust.template.json](trust.template.json) 至运营方独立管理的目录，由运营方通过约定渠道核实主体与公钥的绑定，再填入实际值。每个 `public_key` 填 OpenSSH 公钥的算法和 Base64 两字段。研究作者与独立评审人须实际分离，评审人应由真实后端或平台授予只读访问。私钥由签署方在各自受控环境中保管。

下列命令中的 `WORKSPACE`、`TRUST`、`AUTHOR`、`EXPIRY` 和各冻结引用代表运营方填写的实际参数。各签署方会收到相应的原始 JSON 文件与冻结证据。把各人返回的原始 JSON 和对应 `.sig` 一起归档到同一研究工作区下的 `receipts/`。保存签名前的字节，签署后保持 JSON 字节不变。

## 1. 授权方和前置评审人

先冻结 RunSpec，再用运营方提供的截止时间生成授权方待签文件。

```powershell
python formal.py WORKSPACE prepare AUTHOR
python formal.py WORKSPACE packet authority SPEC --trust TRUST --expires-at EXPIRY
```

授权方检查精确的协议、RunSpec、研究作者、独立评审人安排和授权截止时间。前置评审人按只读路径审查同一 RunSpec，提供原始评审回执、结论、理由和实际决定时间。使用这些实测结果冻结评审并生成它的待签文件。

```powershell
python formal.py WORKSPACE freeze-review pre SPEC --trust TRUST --raw-receipt REVIEW_RESPONSE --findings "ACTUAL_FINDINGS" --verdict VERDICT --decided-at DECIDED_AT --read-only
python formal.py WORKSPACE packet reviewer PRE_REVIEW --trust TRUST
```

`PRE_REVIEW` 取自 `freeze-review` 的输出。实际拒绝或阻塞时保留证据和 verdict。修订须形成新的冻结被评版本与评审。

## 2. 执行后端和后置评审人

授权与前置评审签名通过后，由受控执行环境运行已冻结的 RunSpec。保存返回的结论引用和关联的 Run、Assessment。

```powershell
python formal.py WORKSPACE run SPEC PRE_REVIEW --trust TRUST
python formal.py WORKSPACE packet backend RUN --trust TRUST --pre-review PRE_REVIEW
```

后端签署人用原始作业记录核对 Run、RunSpec、前置评审、开始与完成时间及成功终态。后置评审人以只读方式检查精确 Assessment 及其原始 Run 观测，再冻结实际评审。

```powershell
python formal.py WORKSPACE freeze-review post ASSESSMENT --trust TRUST --raw-receipt REVIEW_RESPONSE --findings "ACTUAL_FINDINGS" --verdict VERDICT --decided-at DECIDED_AT --read-only
python formal.py WORKSPACE packet reviewer POST_REVIEW --trust TRUST
```

## 3. 签署与部署验收

每位签署人独立核对自己的冻结材料和程序输出的待签文件，在自己的环境中使用已注册的密钥生成分离签名。OpenSSH 将签名写为 `PACKET.json.sig`。[OpenSSH 签名与验签参考](https://man.openbsd.org/ssh-keygen.1)

```powershell
ssh-keygen -Y sign -n brainx-research-v1 -f SIGNER_KEY PACKET.json
```

签署完成后，运行同源验收。只有部署结果达到 `QUALIFIED`，下列命令才返回成功退出码。指定 `--markdown` 可生成供 Studio 导入的同一检查报告。

```powershell
python formal.py WORKSPACE check CONCLUSION PRE_REVIEW POST_REVIEW --trust TRUST --require-qualified
```

完整回执文件名和字段见 [签名评审规范](attested-review.md)。当前交付是信任模板和待签材料生成流程，实际部署验收从运营方提供的信任配置开始。
