"""Apply the requested limited-resource plan, preserving deferred designs."""
from pathlib import Path
import json, shutil
from collections import Counter

BASE=Path(__file__).resolve().parent
CORE=['ProjectHGNN','HGNNStandard','MLP','HGNN_Supervised','HGNN_SAC','HGNN_Evolution','HGNN_Full','KLENT','PGXCheckpoint','Random','Untrained','UCT']
catalog_path=BASE/'Pseudocode/catalog.json'
catalog=json.loads(catalog_path.read_text())
if not (BASE/'Pseudocode/catalog.before_resource_selection.json').exists():
    shutil.copy2(catalog_path,BASE/'Pseudocode/catalog.before_resource_selection.json')
search={'AlphaZero','Polygames','GeneralisedAlphaZero','MuZero','GumbelMuZero','TRPOAlphaZero','GumbelAlphaZero'}
transfer={'TransferPolygames','GRUSM_ESP','AMAGO2','Net2Net','NetworkMorphism','STRIPS_HGN','HyperFM','Dragonchess_CMAES'}
evolution={'ERL','PDERL','EPO','TD3','EvoRL'}
decisions=[]
for item in catalog['baselines']:
    id=item['id']; keep=id in CORE
    if id in ('KLENT','PGXCheckpoint'):
        cost='Đo trực tiếp trong pilot Hex; xem resources.json'
        reason='Có implementation/nguồn tương thích Hex. Dùng làm hai baseline chạy thử trong giới hạn 2 giờ.'
    elif id.startswith('HGNN_') and keep:
        cost='Trung bình; EA tăng số fitness games. Chưa đo nhánh này trong đợt hiện tại.'
        reason='Đối chứng thiết yếu để tách đóng góp supervised, SAC và tiến hóa. Giữ thiết kế, không train trong pilot 2 giờ.'
    elif id in ('ProjectHGNN','HGNNStandard','MLP'):
        cost='Thấp đến trung bình với mạng nhỏ; phụ thuộc pipeline/budget, chưa có phép đo riêng.'
        reason='Giữ tham chiếu kiến trúc dự án, HGNN chuẩn và một backbone MLP đơn giản. Không tính descriptor ProjectHGNN thành một lần train bổ sung.'
    elif id in ('Random','Untrained'):
        cost='Không train; inference nhẹ, nhưng match rollout vẫn có chi phí.'
        reason='Sanity/calibration cần thiết. Không dùng làm bằng chứng chính về sức mạnh.'
    elif id=='UCT':
        cost='Search CPU có thể tốn thời gian; phải giới hạn node hoặc thời gian mỗi nước.'
        reason='Giữ một đối thủ search tổng quát. Chưa có implementation UCT riêng trong thư mục này, không chạy trong pilot.'
    elif id in search:
        cost='Cao nếu train đầy đủ: nhiều search rollouts/self-play; C++/JNI/GDL hoặc learned dynamics làm tăng tích hợp.'
        reason='Hoãn search-based training và stack phức tạp; PGX policy checkpoint cho đối thủ đã học sẵn trên Hex trước.'
    elif id=='C1':
        cost='Khoảng 8,045 GB weights chưa tính runtime/KV cache; đĩa còn khoảng 10 GiB. Fine-tune native cần tài nguyên khác Mac CPU.'
        reason='Hoãn do footprint, độ trễ LLM và game chỉ Chess; không phù hợp pilot Hex và dự trữ đĩa.'
    elif id in evolution:
        cost='Cao về tích hợp hoặc số population evaluations; TD3/PDERL/ERL cần kiểm adaptation continuous→discrete.'
        reason='Hoãn vì trùng câu hỏi EA/RL đã có ablation dự án và chưa có board-game adaptation được kiểm chứng.'
    elif id in transfer:
        cost='Tăng theo source→target, nhiều checkpoint/arms và thử task; nhiều mục chưa tương thích/source chưa xác minh.'
        reason='Hoãn transfer/meta-RL/transforms trong pilot. HyperFM thiếu source đúng; Dragonchess/STRIPS thiếu task mapping.'
    elif id in ('HGNN_NoCrossover','HGNN_MutationVariant'):
        cost='Thêm full training runs trên mỗi game/seed và chi phí fitness.'
        reason='Hoãn operator ablation đến khi full so với SAC cho tín hiệu hoặc operator là đóng góp chính.'
    elif id in ('Heuristic','Minimax','MCTS','Engine'):
        cost='Training có thể bằng 0 nhưng thêm heuristic/engine adapters; search chi phí theo nhánh. MCTS có thể trùng UCT.'
        reason='Giữ một UCT và hai đối thủ neural trước. Hoãn do phạm vi/tích hợp/trùng lặp, không khẳng định tất cả đều tốn compute.'
    elif id in ('AlphaZeroGeneralCheckpoint','PublicCheckpoint'):
        cost='Có thể nhẹ khi inference; cần xác minh nguồn/game/checkpoint. Othello chưa có môi trường dự án.'
        reason='PGXCheckpoint bao phủ nhu cầu đối thủ pretrained cùng Hex. Hoãn mục generic/game chưa tương thích.'
    else:
        cost='Thấp đến cao tùy backbone/batch; chưa đo. Tuning và dependency thêm làm tăng số thử nghiệm.'
        reason='Hoãn backbone bổ sung để giữ MLP/HGNN chuẩn/dự án trước; không kết luận backbone này kém hoặc chắc chắn đắt.'
    if not keep:
        src=BASE/id;dst=BASE/'Deferred'/id
        if src.exists():
            if any(p.name not in ('pseudocode','.DS_Store') for p in src.iterdir()):
                raise RuntimeError('Do not move implementation/source without review: '+id)
            dst.parent.mkdir(exist_ok=True);shutil.move(str(src),str(dst))
        if not dst.exists():raise FileNotFoundError(dst)
        item['upstream_path']=f'Baseline_Model/Deferred/{id}/upstream'
        item['pseudocode_path']=f'Baseline_Model/Deferred/{id}/pseudocode'
        spec=dst/'pseudocode/spec.json'
    else:spec=BASE/id/'pseudocode/spec.json'
    item['resource_decision']='Giữ ưu tiên' if keep else 'Hoãn'
    item['resource_reason']=reason;item['resource_cost']=cost
    item['actual_run_this_round']=id in ('KLENT','PGXCheckpoint')
    if id=='PGXCheckpoint':item['source_status']='official_pgx_v2.5.0_source_and_hex_checkpoint_downloaded'
    if id=='KLENT':item['source_status']='official_pinned_source_and_local_smoke_checkpoint'
    spec.write_text(json.dumps(item,ensure_ascii=False,indent=2)+'\n')
    decisions.append({k:item[k] for k in ('id','group','resource_decision','resource_reason','resource_cost','pseudocode_path','actual_run_this_round')})
catalog_path.write_text(json.dumps(catalog,ensure_ascii=False,indent=2)+'\n')
plan={'budget':{'total_wall_time_cap_seconds':7200,'purpose':'pipeline_check_only','training_strength_claims_allowed':False,
                 'concurrency':'One measured learning/match job at a time where possible; other apps may affect wall time'},
      'active_catalog_ids':CORE,'actual_run_ids':['KLENT','PGXCheckpoint'],
      'deferred_catalog_ids':[r['id'] for r in decisions if r['resource_decision']=='Hoãn'],
      'allocation_minutes':{'setup_download':15,'correctness':15,'klent_training':20,'matched_tests':40,'report':10,'reserve':20},
      'next_phase_optional':{'backbones':['ProjectHGNN','HGNNStandard','MLP'],'pipelines':['supervised','supervised_sac','supervised_evolution','supervised_sac_evolution'],
                             'games':['Hex','Qubic'],'seeds':[0,1,2],'planned_training_jobs':72,'not_part_of_2_hour_budget':True},
      'selection':decisions}
(BASE/'RESOURCE_SELECTION.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2)+'\n')
suites_path=BASE/'Pseudocode/configs/suites.json';suites=json.loads(suites_path.read_text())
suites['current_selected_profile']='limited_pipeline_2h'
suites['limited_pipeline_2h']={'wall_seconds_cap':7200,'actual_run_ids':['KLENT','PGXCheckpoint'],'game':{'id':'Hex','size':11,'swap':True},'native_training_steps_KLENT':256,'games_per_random_test':6,'games_duel':4,'purpose':'plumbing_only'}
suites['deadline']['status']='deferred_previous_design';suites['full']['status']='deferred_previous_design'
suites_path.write_text(json.dumps(suites,ensure_ascii=False,indent=2)+'\n')
groups_path=BASE/'Pseudocode/configs/experiment_groups.json';groups=json.loads(groups_path.read_text())
groups['selected_active_ids']=CORE;groups['deferred_ids']=plan['deferred_catalog_ids']
groups_path.write_text(json.dumps(groups,ensure_ascii=False,indent=2)+'\n')
coverage='# Danh mục sau giới hạn tài nguyên\n\n12 mục ưu tiên, chỉ KLENT và PGXCheckpoint chạy thật trong đợt tối đa 2 giờ. 40 mục hoãn được chuyển nguyên hồ sơ vào Deferred.\n\n| Trạng thái | Nhóm | Baseline | Hồ sơ | Lý do |\n|---|---|---|---|---|\n'
for item in sorted(catalog['baselines'],key=lambda r:(r['id'] not in CORE,r['group'])):
    rel='../'+('' if item['id'] in CORE else 'Deferred/')+item['id']+'/pseudocode/spec.json'
    coverage+=f'| {item["resource_decision"]} | {item["group"]} | {item["id"]} | [spec]({rel}) | {item["resource_reason"]} |\n'
(BASE/'Pseudocode/COVERAGE.md').write_text(coverage)
print(json.dumps({'kept':len(CORE),'deferred':len(plan['deferred_catalog_ids']),'actually_run':plan['actual_run_ids']}))
